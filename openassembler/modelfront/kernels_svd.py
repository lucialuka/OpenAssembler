"""Square FP32 SVD via one-sided complex Jacobi rotations."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, _float, canonical, shape_of

SWEEPS = 14
ROTATION_TOLERANCE = 4e-7
RANK_TOLERANCE = 5e-8
ORTHOGONALITY_TOLERANCE = 2e-4
SVD_DID_NOT_CONVERGE = 4
ZERO = "0f00000000"
ONE = "0f3f800000"


def _warp_reduce(register, op):
    return [line for delta in (16, 8, 4, 2, 1)
            for line in (f"shfl.sync.bfly.b32 %ft,{register},{delta},31,0xffffffff;",
                         f"{op} {register},{register},%ft;")]


def _load_pair(imaginary_offset):
    return [
        "mov.f32 %xr,0f00000000; mov.f32 %xi,0f00000000;",
        "mov.f32 %yr,0f00000000; mov.f32 %yi,0f00000000;",
        "@%row ld.shared.f32 %xr,[%px]; @%row ld.shared.f32 %yr,[%py];",
        f"@%row ld.shared.f32 %xi,[%px+{imaginary_offset}]; @%row ld.shared.f32 %yi,[%py+{imaginary_offset}];",
    ]


def _rotate_pair(imaginary_offset):
    # x' = c*x - conj(z)*y, y' = z*x + c*y, with z = s*phase(x^H y).
    return [
        "mul.rn.f32 %ur,%xr,%cos; fma.rn.f32 %ur,%neg_sin_r,%yr,%ur; fma.rn.f32 %ur,%neg_sin_i,%yi,%ur;",
        "mul.rn.f32 %ui,%xi,%cos; fma.rn.f32 %ui,%neg_sin_r,%yi,%ui; fma.rn.f32 %ui,%sin_i,%yr,%ui;",
        "mul.rn.f32 %vr,%yr,%cos; fma.rn.f32 %vr,%sin_r,%xr,%vr; fma.rn.f32 %vr,%neg_sin_i,%xi,%vr;",
        "mul.rn.f32 %vi,%yi,%cos; fma.rn.f32 %vi,%sin_r,%xi,%vi; fma.rn.f32 %vi,%sin_i,%xr,%vi;",
        "@%row st.shared.f32 [%px],%ur; @%row st.shared.f32 [%py],%vr;",
        f"@%row st.shared.f32 [%px+{imaginary_offset}],%ui; @%row st.shared.f32 [%py+{imaginary_offset}],%vi;",
    ]


def _norm_squared(real, imag, result):
    return [f"mul.rn.f32 {result},{real},{real};", f"fma.rn.f32 {result},{imag},{imag},{result};"]


def _conj_dot():
    return [
        "mul.rn.f32 %gr,%xr,%yr; fma.rn.f32 %gr,%xi,%yi,%gr;",
        "neg.f32 %ft,%xi; mul.rn.f32 %gi,%xr,%yi; fma.rn.f32 %gi,%ft,%yr,%gi;",
        *_warp_reduce("%gr", "add.rn.f32"), *_warp_reduce("%gi", "add.rn.f32"),
    ]


def _column_pair(edge, width, skip):
    # A round-robin tournament visits every pair once per sweep. An odd
    # matrix size adds one unused column so every warp keeps its full mask.
    return [
        "add.u32 %lp,%round,%warp;",
        f"rem.u32 %lp,%lp,{edge}; add.u32 %lq,%round,{edge}; sub.u32 %lq,%lq,%warp; rem.u32 %lq,%lq,{edge};",
        f"selp.u32 %lp,{edge},%lp,%warp0;",
        f"setp.ge.u32 %p,%lp,{width}; setp.ge.u32 %q,%lq,{width}; or.pred %p,%p,%q; @%p bra {skip};",
        f"mad.lo.u32 %px,%lp,{width},%lane; mad.lo.u32 %py,%lq,{width},%lane;",
        "mad.lo.u32 %px,%px,4,%m; mad.lo.u32 %py,%py,4,%m;",
    ]


def svd_geometry(shape):
    if not 2 <= len(shape) <= 8 or shape[-1] != shape[-2] or not 2 <= shape[-1] <= 32:
        raise ValueError("Jacobi SVD requires square matrices of size 2–32 and rank 2–8")
    width = shape[-1]
    batch = math.prod(shape[:-2])
    packed_width = 4 * width * width + width
    shape_of({"shape": [batch, packed_width]})
    return width, batch, packed_width


def emit_svd(inputs, output, attrs):
    shapes = tuple(shape_of(spec) for spec in inputs)
    out = shape_of(output)
    if len(shapes) != 2 or shapes[0] != shapes[1] or attrs:
        raise ValueError("Jacobi SVD requires matching real and imaginary input arrays")
    n, batch, packed_width = svd_geometry(shapes[0])
    area = n * n
    if out != (batch, packed_width):
        raise ValueError("Jacobi SVD needs packed U.real, U.imag, s, Vh.real and Vh.imag")
    edge = n + n % 2 - 1
    warps = (edge + 1) // 2
    threads = warps * 32
    lane_bytes = 4 * area
    v_off = 2 * lane_bytes
    op = "jacobi_svd"
    name = "oa_model_" + hashlib.sha256(canonical([op, shapes, out])).hexdigest()[:20]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output,.param .u64 status) {{",
        f".shared .align 16 .b8 matrix[{4 * lane_bytes}];",
        f".shared .align 4 .b8 norms[{4*n}]; .shared .align 4 .b8 order[{4*n}];",
        f".shared .align 4 .b8 peaks[{4*warps}]; .shared .align 4 .b8 summary[8];",
        ".reg .b64 %ar, %ai, %out, %gd, %go;",
        ".reg .b32 %thread,%b,%warp,%lane,%m,%peak,%norm,%order,%summary,%j,%i,%r,%k,%col,%idx,%lp,%lq,%px,%py,%addr,%sweep,%round,%rank,%at,%pick,%best,%phase;",
        ".reg .pred %p,%q,%row,%warp0,%first,%done,%bad;",
        ".reg .f32 %xr,%xi,%yr,%yi,%ur,%ui,%vr,%vi,%gr,%gi,%g,%ft,%fy,%an,%bn,%delta,%t,%cos,%sin_r,%sin_i,%neg_sin_r,%neg_sin_i,%scale,%cut;",
        "mov.u32 %thread,%tid.x; mov.u32 %b,%ctaid.x; and.b32 %lane,%thread,31; shr.u32 %warp,%thread,5;",
        "setp.eq.u32 %warp0,%warp,0; setp.eq.u32 %first,%thread,0;",
        f"setp.lt.u32 %row,%lane,{n}; mov.u32 %m,matrix; mov.u32 %norm,norms; mov.u32 %order,order; mov.u32 %summary,summary;",
        "ld.param.u64 %ar,[a0]; ld.param.u64 %ai,[a1]; ld.param.u64 %out,[output];",
        f"mul.wide.u32 %gd,%b,{lane_bytes}; add.u64 %ar,%ar,%gd; add.u64 %ai,%ai,%gd;",
        f"mul.wide.u32 %go,%b,{4*out[1]}; add.u64 %out,%out,%go;",
        # The input and output are row-major. Shared matrices are column-major
        # so a warp reads the rows of a pair of columns at adjacent addresses.
        f"mov.u32 %j,%thread; mov.f32 %scale,{ZERO};",
        f"read_matrix: setp.ge.u32 %p,%j,{area}; @%p bra reduce_scale;",
        f"div.u32 %col,%j,{n}; rem.u32 %r,%j,{n}; mad.lo.u32 %i,%r,{n},%col;",
        "mul.wide.u32 %gd,%i,4; add.u64 %go,%ar,%gd; ld.global.f32 %xr,[%go];",
        "add.u64 %go,%ai,%gd; ld.global.f32 %xi,[%go];",
        f"mad.lo.u32 %addr,%j,4,%m; st.shared.f32 [%addr],%xr; st.shared.f32 [%addr+{lane_bytes}],%xi;",
        "abs.f32 %ft,%xr; max.f32 %scale,%scale,%ft; abs.f32 %ft,%xi; max.f32 %scale,%scale,%ft;",
        f"add.u32 %j,%j,{threads}; bra read_matrix;",
        "reduce_scale:", *_warp_reduce("%scale", "max.f32"),
        "mov.u32 %peak,peaks; setp.eq.u32 %p,%lane,0; mad.lo.u32 %addr,%warp,4,%peak;",
        "@%p st.shared.f32 [%addr],%scale; bar.sync 0;",
        "@!%warp0 bra broadcast_scale;",
        f"setp.lt.u32 %p,%lane,{warps}; mad.lo.u32 %addr,%lane,4,%peak; mov.f32 %scale,{ZERO};",
        "@%p ld.shared.f32 %scale,[%addr];", *_warp_reduce("%scale", "max.f32"),
        f"setp.eq.f32 %p,%scale,{ZERO}; selp.f32 %scale,{ONE},%scale,%p;",
        "@%first st.shared.f32 [%summary],%scale;",
        "broadcast_scale: bar.sync 0; ld.shared.f32 %scale,[%summary]; mov.u32 %j,%thread;",
        f"init_matrix: setp.ge.u32 %p,%j,{area}; @%p bra sweep_begin;",
        f"div.u32 %col,%j,{n}; rem.u32 %r,%j,{n}; mad.lo.u32 %addr,%j,4,%m;",
        f"ld.shared.f32 %xr,[%addr]; ld.shared.f32 %xi,[%addr+{lane_bytes}];",
        "div.rn.f32 %xr,%xr,%scale; div.rn.f32 %xi,%xi,%scale;",
        f"st.shared.f32 [%addr],%xr; st.shared.f32 [%addr+{lane_bytes}],%xi;",
        f"setp.eq.u32 %p,%r,%col; selp.f32 %yr,{ONE},{ZERO},%p; mov.f32 %yi,{ZERO};",
        f"st.shared.f32 [%addr+{v_off}],%yr; st.shared.f32 [%addr+{v_off+lane_bytes}],%yi;",
        f"add.u32 %j,%j,{threads}; bra init_matrix;",
        "sweep_begin: bar.sync 0; mov.u32 %sweep,0;",
        "next_sweep: mov.u32 %round,0;",
        "rotate:", *_column_pair(edge, n, "rotated"),
        *_load_pair(lane_bytes),
        *_norm_squared("%xr", "%xi", "%an"), *_norm_squared("%yr", "%yi", "%bn"),
        *_warp_reduce("%an", "add.rn.f32"), *_warp_reduce("%bn", "add.rn.f32"),
        *_conj_dot(), *_norm_squared("%gr","%gi","%g"),
        "sqrt.rn.f32 %g,%g; sqrt.rn.f32 %ft,%an; sqrt.rn.f32 %fy,%bn; mul.rn.f32 %ft,%ft,%fy;",
        f"mul.rn.f32 %ft,%ft,{_float(ROTATION_TOLERANCE)}; setp.le.f32 %p,%g,%ft; @%p bra rotated;",
        "sub.rn.f32 %delta,%bn,%an; mul.rn.f32 %delta,%delta,0f3f000000;",
        "mul.rn.f32 %ft,%g,%g; fma.rn.f32 %ft,%delta,%delta,%ft; sqrt.rn.f32 %ft,%ft;",
        f"abs.f32 %fy,%delta; add.rn.f32 %ft,%ft,%fy; div.rn.f32 %t,%g,%ft; copysign.f32 %t,%delta,%t;",
        f"fma.rn.f32 %ft,%t,%t,{ONE}; rsqrt.approx.ftz.f32 %cos,%ft; mul.rn.f32 %t,%t,%cos;",
        "div.rn.f32 %sin_r,%gr,%g; div.rn.f32 %sin_i,%gi,%g;",
        "mul.rn.f32 %sin_r,%sin_r,%t; mul.rn.f32 %sin_i,%sin_i,%t;",
        "neg.f32 %neg_sin_r,%sin_r; neg.f32 %neg_sin_i,%sin_i;",
        *_rotate_pair(lane_bytes),
        f"add.u32 %px,%px,{v_off}; add.u32 %py,%py,{v_off};",
        *_load_pair(lane_bytes), *_rotate_pair(lane_bytes),
        f"rotated: bar.sync 0; add.u32 %round,%round,1; setp.lt.u32 %p,%round,{edge}; @%p bra rotate;",
        f"add.u32 %sweep,%sweep,1; setp.lt.u32 %p,%sweep,{SWEEPS}; @%p bra next_sweep;",
        "mov.u32 %col,%warp;",
        f"measure: setp.ge.u32 %p,%col,{n}; @%p bra sort_begin;",
        f"mad.lo.u32 %px,%col,{n},%lane; mad.lo.u32 %px,%px,4,%m;",
        "mov.u32 %py,%px;", *_load_pair(lane_bytes),
        *_norm_squared("%xr", "%xi", "%an"), *_warp_reduce("%an", "add.rn.f32"),
        "sqrt.rn.f32 %an,%an; setp.eq.u32 %p,%lane,0; mad.lo.u32 %addr,%col,4,%norm;",
        "@%p st.shared.f32 [%addr],%an; mad.lo.u32 %addr,%col,4,%order; @%p st.shared.u32 [%addr],%col;",
        f"add.u32 %col,%col,{warps}; bra measure;",
        "sort_begin: bar.sync 0; @!%first bra sort_end; mov.u32 %col,0; mov.u32 %rank,0;",
        # Keep norms indexed by their original column. Only the permutation is sorted.
        "place_column: mov.u32 %j,%col; mov.u32 %at,%col; mov.u32 %best,%col; mov.f32 %an,0fbf800000;",
        "find_column: mad.lo.u32 %addr,%j,4,%order; ld.shared.u32 %pick,[%addr];",
        "mad.lo.u32 %addr,%pick,4,%norm; ld.shared.f32 %bn,[%addr]; setp.gt.f32 %p,%bn,%an;",
        "selp.f32 %an,%bn,%an,%p; selp.u32 %at,%j,%at,%p; selp.u32 %best,%pick,%best,%p;",
        f"add.u32 %j,%j,1; setp.lt.u32 %p,%j,{n}; @%p bra find_column;",
        "mad.lo.u32 %px,%col,4,%order; mad.lo.u32 %py,%at,4,%order; ld.shared.u32 %idx,[%px];",
        "st.shared.u32 [%px],%best; st.shared.u32 [%py],%idx;",
        f"setp.eq.u32 %p,%col,0; @%p mul.rn.f32 %cut,%an,{_float(RANK_TOLERANCE)};",
        "setp.gt.f32 %p,%an,%cut; @%p add.u32 %rank,%rank,1;",
        f"add.u32 %col,%col,1; setp.lt.u32 %p,%col,{n}; @%p bra place_column;",
        "st.shared.u32 [%summary+4],%rank;",
        "sort_end: bar.sync 0; ld.shared.u32 %rank,[%summary+4]; mov.u32 %col,%warp;",
        "normalize: setp.ge.u32 %p,%col,%rank; @%p bra fill_nullspace;",
        "mad.lo.u32 %addr,%col,4,%order; ld.shared.u32 %idx,[%addr];",
        "mad.lo.u32 %addr,%idx,4,%norm; ld.shared.f32 %an,[%addr];",
        f"mad.lo.u32 %px,%idx,{n},%lane; mad.lo.u32 %px,%px,4,%m;",
        f"@%row ld.shared.f32 %xr,[%px]; @%row ld.shared.f32 %xi,[%px+{lane_bytes}];",
        "@%row div.rn.f32 %xr,%xr,%an; @%row div.rn.f32 %xi,%xi,%an;",
        f"@%row st.shared.f32 [%px],%xr; @%row st.shared.f32 [%px+{lane_bytes}],%xi;",
        f"add.u32 %col,%col,{warps}; bra normalize;",
        "fill_nullspace: bar.sync 0; @!%warp0 bra all_columns; mov.u32 %col,%rank;",
        f"basis_vector: setp.ge.u32 %p,%col,{n}; @%p bra all_columns;",
        # Choose the coordinate vector whose orthogonal projection has the largest norm.
        f"mov.u32 %j,0; selp.f32 %an,{ONE},0fbf800000,%row;",
        "basis_pivot: setp.ge.u32 %p,%j,%col; @%p bra pick_row;",
        "mad.lo.u32 %addr,%j,4,%order; ld.shared.u32 %idx,[%addr];",
        f"mad.lo.u32 %px,%idx,{n},%lane; mad.lo.u32 %px,%px,4,%m;",
        f"@%row ld.shared.f32 %xr,[%px]; @%row ld.shared.f32 %xi,[%px+{lane_bytes}];",
        *_norm_squared("%xr","%xi","%bn"),
        "@%row sub.rn.f32 %an,%an,%bn; add.u32 %j,%j,1; bra basis_pivot;",
        "pick_row: mov.u32 %pick,%lane;",
    ]
    for delta in (16, 8, 4, 2, 1):
        lines += [
            f"shfl.sync.bfly.b32 %ft,%an,{delta},31,0xffffffff; shfl.sync.bfly.b32 %k,%pick,{delta},31,0xffffffff;",
            "setp.gt.f32 %p,%ft,%an; setp.eq.f32 %q,%ft,%an; setp.lt.u32 %done,%k,%pick; and.pred %q,%q,%done;",
            "or.pred %p,%p,%q; selp.f32 %an,%ft,%an,%p; selp.u32 %pick,%k,%pick,%p;",
        ]
    lines += [
        f"setp.eq.u32 %p,%lane,%pick; selp.f32 %ur,{ONE},{ZERO},%p; mov.f32 %ui,{ZERO};",
        # Two modified Gram–Schmidt passes keep null columns orthonormal.
        "mov.u32 %phase,0; orthogonalize: mov.u32 %j,0;",
        "subtract_projection: setp.ge.u32 %p,%j,%col; @%p bra next_projection;",
        "mad.lo.u32 %addr,%j,4,%order; ld.shared.u32 %idx,[%addr];",
        f"mad.lo.u32 %px,%idx,{n},%lane; mad.lo.u32 %px,%px,4,%m; mov.u32 %py,%px;",
        *_load_pair(lane_bytes), "mov.f32 %yr,%ur; mov.f32 %yi,%ui;", *_conj_dot(),
        "neg.f32 %ft,%gr; fma.rn.f32 %ur,%ft,%xr,%ur; fma.rn.f32 %ui,%ft,%xi,%ui;",
        "fma.rn.f32 %ur,%gi,%xi,%ur; neg.f32 %ft,%gi; fma.rn.f32 %ui,%ft,%xr,%ui;",
        "add.u32 %j,%j,1; bra subtract_projection;",
        "next_projection: add.u32 %phase,%phase,1; setp.lt.u32 %p,%phase,2; @%p bra orthogonalize;",
        *_norm_squared("%ur","%ui","%an"), *_warp_reduce("%an", "add.rn.f32"),
        "sqrt.rn.f32 %an,%an; div.rn.f32 %ur,%ur,%an; div.rn.f32 %ui,%ui,%an;",
        "mad.lo.u32 %addr,%col,4,%order; ld.shared.u32 %idx,[%addr];",
        f"mad.lo.u32 %px,%idx,{n},%lane; mad.lo.u32 %px,%px,4,%m;",
        f"@%row st.shared.f32 [%px],%ur; @%row st.shared.f32 [%px+{lane_bytes}],%ui;",
        "add.u32 %col,%col,1; bra basis_vector;",
        "all_columns: bar.sync 0; mov.u32 %round,0; setp.ne.u32 %bad,%thread,%thread;",
        # Check the final left basis after discarding small singular values
        # and completing the null space. No input-dependent extra sweeps.
        "check_basis:", *_column_pair(edge, n, "checked_pair"),
        *_load_pair(lane_bytes), *_conj_dot(), *_norm_squared("%gr", "%gi", "%g"),
        f"setp.gtu.f32 %p,%g,{_float(ORTHOGONALITY_TOLERANCE**2)}; or.pred %bad,%bad,%p;",
        f"checked_pair: add.u32 %round,%round,1; setp.lt.u32 %p,%round,{edge}; @%p bra check_basis;",
        "setp.eq.u32 %p,%lane,0; and.pred %p,%p,%bad; @!%p bra write_begin;",
        "ld.param.u64 %gd,[status];",
        f"atom.global.exch.b32 %idx,[%gd],{SVD_DID_NOT_CONVERGE};",
        "write_begin: mov.u32 %j,%thread;",
        f"write_vectors: setp.ge.u32 %p,%j,{area}; @%p bra write_values;",
        f"div.u32 %r,%j,{n}; rem.u32 %col,%j,{n};",
        "mad.lo.u32 %addr,%col,4,%order; ld.shared.u32 %idx,[%addr];",
        f"mad.lo.u32 %px,%idx,{n},%r; mad.lo.u32 %px,%px,4,%m;",
        "mad.lo.u32 %addr,%r,4,%order; ld.shared.u32 %idx,[%addr];",
        f"mad.lo.u32 %py,%idx,{n},%col; mad.lo.u32 %py,%py,4,%m;",
        f"ld.shared.f32 %xr,[%px]; ld.shared.f32 %xi,[%px+{lane_bytes}];",
        f"ld.shared.f32 %yr,[%py+{v_off}]; ld.shared.f32 %yi,[%py+{v_off+lane_bytes}]; neg.f32 %yi,%yi;",
        "mul.wide.u32 %gd,%j,4; add.u64 %go,%out,%gd;",
        f"st.global.f32 [%go],%xr; st.global.f32 [%go+{lane_bytes}],%xi;",
        f"st.global.f32 [%go+{v_off+4*n}],%yr; st.global.f32 [%go+{v_off+4*n+lane_bytes}],%yi;",
        f"add.u32 %j,%j,{threads}; bra write_vectors;",
        f"write_values: setp.ge.u32 %p,%thread,{n}; @%p bra finish;",
        "mad.lo.u32 %addr,%thread,4,%order; ld.shared.u32 %idx,[%addr];",
        f"mad.lo.u32 %addr,%idx,4,%norm; ld.shared.f32 %an,[%addr]; setp.lt.u32 %p,%thread,%rank; selp.f32 %an,%an,{ZERO},%p;",
        "mul.rn.f32 %an,%an,%scale; mul.wide.u32 %gd,%thread,4; add.u64 %go,%out,%gd;",
        f"st.global.f32 [%go+{v_off}],%an;",
        "finish: ret;", "}",
    ]
    return KernelSpec(name, op, shapes, out, {}, (batch, 1, 1), threads, "\n".join(lines) + "\n")
