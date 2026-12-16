"""Shape-general FP32 kernels for native model graphs.

These replace the per-shape tables that previously admitted fast kernels only
for individually measured contracts. Every kernel here handles arbitrary
positive shapes: tile tails are handled by clamping operand rows (the clamped
rows only feed outputs that are never stored) and by zero-filling the K tail.

Arithmetic contract: FP32 storage, FP32 FMA accumulation in increasing K order
per output element (one rounding per multiply-add), deterministic reductions.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math

from .kernels import canonical

# (BM, BN, BK, TM, TN). Threads = (BM // TM) * (BN // TN) = 256 for every tile.
GEMM_TILES = {
    "128x128": (128, 128, 8, 8, 8),
    "64x64": (64, 64, 16, 4, 4),
    "64x32": (64, 32, 16, 4, 2),
    "32x64": (32, 64, 16, 2, 4),
    "32x32": (32, 32, 16, 2, 2),
    "16x32": (16, 32, 16, 2, 2),
    "32x32x32": (32, 32, 32, 2, 2),
}
SM_COUNT = 108
PAD = 4  # floats; keeps every shared row 16-byte aligned for vector reads.


def matrix_contract(kernel):
    """Return (batch, M, N, K, A strides, B strides) for linear/bmm variants.

    Output C[b, m, n] = sum_k A[b, m*ar + k*ak] * B[b, n*bc + k*bk].
    Strides are in elements; batch strides cover a whole operand matrix. The
    final item names the input index used as the A (row) and B (column) operand.
    """
    a, b = kernel.inputs[:2]
    op = kernel.op
    if op == "linear":
        (m, k), (n, _) = a, b
        return 1, m, n, k, (k, 1, 0), (k, 1, 0), (0, 1)
    if op == "linear_dx":
        (m, n), (_, k) = a, b
        return 1, m, k, n, (n, 1, 0), (1, k, 0), (0, 1)
    if op == "linear_dw":
        (m, n), (_, k) = a, b
        return 1, n, k, m, (1, n, 0), (1, k, 0), (0, 1)
    if op == "bmm":
        (batch, m, k), (_, _, n) = a, b
        return batch, m, n, k, (k, 1, m*k), (1, n, k*n), (0, 1)
    if op == "bmm_dx":
        (batch, m, n), (_, k, _) = a, b
        return batch, m, k, n, (n, 1, m*n), (n, 1, k*n), (0, 1)
    if op == "bmm_dw":
        (batch, m, n), (_, _, k) = a, b
        return batch, k, n, m, (1, k, m*k), (1, n, m*n), (1, 0)
    raise ValueError(f"{op} is not a matrix product")


def choose_tile(batch, m, n):
    def ctas(name):
        bm, bn = GEMM_TILES[name][:2]
        return batch * math.ceil(m / bm) * math.ceil(n / bn)
    if ctas("128x128") >= SM_COUNT:
        return "128x128"
    if ctas("64x64") >= SM_COUNT // 2:
        return "64x64"
    return "32x32"


def dense_linear_tile(m, n, k):
    """Select the dense forward tile for shapes with enough independent CTAs."""
    return "64x64" if m >= 384 and n >= 1024 and k >= 384 else None


def _f(x):
    from .kernels import _float
    return _float(x)


class _Ptx:
    """PTX line buffer with fresh single-assignment register names."""

    def __init__(self):
        self.lines = []
        self.counters = {"r": 100, "rd": 64, "p": 8}

    def fresh(self, kind):
        self.counters[kind] += 1
        return f"%{kind}{self.counters[kind]}"

    def __call__(self, *lines):
        self.lines.extend(lines)


class Strided:
    """Operand element (row, k) at ``param + (b*sb + row*rs + k*ks) * 4``."""

    gathers = False
    batch_period = None
    load_width = 1

    def __init__(self, param, rs, ks, sb, extent, *, batch_repeat=1):
        self.param, self.rs, self.ks, self.sb, self.extent = param, rs, ks, sb, extent
        self.batch_repeat = batch_repeat
        # The contiguous global dimension varies fastest across threads.
        self.row_fast = not (ks == 1 or rs != 1)

    def bind(self, P, batch, ridx, kidx, origin, slots, K, BK):
        self.P, self.K, self.BK, self.kidx, self.slots = P, K, BK, kidx, slots
        base = P.fresh("rd")
        P(f"ld.param.u64 {base},[{self.param}];")
        if batch is not None and self.sb:
            if self.batch_period is not None:
                _, batch = _divmod(P, batch, self.batch_period)
            if self.batch_repeat != 1:
                batch, _ = _divmod(P, batch, self.batch_repeat)
            wide, moved = P.fresh("rd"), P.fresh("rd")
            P(f"mul.wide.u32 {wide},{batch},{self.sb*4}; add.u64 {moved},{base},{wide};")
            base = moved
        if self.load_width == 4:
            low, self.aligned = P.fresh("r"), P.fresh("p")
            P(f"cvt.u32.u64 {low},{base}; and.b32 {low},{low},15;",
              f"setp.eq.u32 {self.aligned},{low},0;")
        wide, self.base = P.fresh("rd"), P.fresh("rd")
        P(f"mul.wide.u32 {wide},{kidx},{self.ks*4}; add.u64 {self.base},{base},{wide};")
        # Slot addresses are 32-bit byte offsets from one 64-bit operand base
        # when the operand spans < 4 GiB (one register per slot instead of two).
        self.narrow = (self.extent - 1) * self.rs * 4 + (K + BK) * self.ks * 4 < 2**32
        self.offsets = []
        for dr, dk in slots:
            row = P.fresh("r")
            P(f"add.u32 {row},{origin},{ridx};")
            if dr:
                shifted = P.fresh("r")
                P(f"add.u32 {shifted},{row},{dr};")
                row = shifted
            clamped = P.fresh("r")
            P(f"min.u32 {clamped},{row},{self.extent-1};")
            if self.narrow:
                offset = P.fresh("r")
                P(f"mul.lo.u32 {offset},{clamped},{self.rs*4};")
                if dk:
                    moved = P.fresh("r")
                    P(f"add.u32 {moved},{offset},{dk*self.ks*4};")
                    offset = moved
            else:
                wide, offset = P.fresh("rd"), P.fresh("rd")
                P(f"mul.wide.u32 {wide},{clamped},{self.rs*4}; add.u64 {offset},{wide},{self.base};")
                if dk:
                    moved = P.fresh("rd")
                    P(f"add.u64 {moved},{offset},{dk*self.ks*4};")
                    offset = moved
            self.offsets.append(offset)

    def load_tile(self, k0, dst):
        P, K, BK = self.P, self.K, self.BK
        shift = None
        if k0 is not None:
            shift = P.fresh("r" if self.narrow else "rd")
            P(f"mul.lo.u32 {shift},{k0},{self.ks*4};" if self.narrow else
              f"mul.wide.u32 {shift},{k0},{self.ks*4};")
        for s in range(0, len(self.slots), self.load_width):
            _, dk = self.slots[s]
            offset = self.offsets[s]
            if self.narrow:
                total = offset
                if shift is not None:
                    total = P.fresh("r")
                    P(f"add.u32 {total},{offset},{shift};")
                wide, address = P.fresh("rd"), P.fresh("rd")
                P(f"mul.wide.u32 {wide},{total},1; add.u64 {address},{self.base},{wide};")
            else:
                address = offset
                if shift is not None:
                    address = P.fresh("rd")
                    P(f"add.u64 {address},{offset},{shift};")
            if self.load_width == 4:
                values = dst[s:s+4]
                P(f"@{self.aligned} ld.global.v4.f32 {{{','.join(values)}}},[{address}];")
                # A contiguous view can still start at an unaligned address.
                P(*[f"@!{self.aligned} ld.global.f32 {value},[{address}+{4*lane}];"
                    for lane, value in enumerate(values)])
            elif K % BK == 0:
                P(f"ld.global.f32 {dst[s]},[{address}];")
            else:
                predicate = _k_predicate(P, self.kidx, k0, dk, K)
                P(f"mov.f32 {dst[s]},0f00000000;", f"@{predicate} ld.global.f32 {dst[s]},[{address}];")


def _k_predicate(P, kidx, k0, dk, K):
    k = kidx
    if k0 is not None:
        k = P.fresh("r")
        P(f"add.u32 {k},{kidx},{k0};")
    if dk:
        shifted = P.fresh("r")
        P(f"add.u32 {shifted},{k},{dk};")
        k = shifted
    predicate = P.fresh("p")
    P(f"setp.lt.u32 {predicate},{k},{K};")
    return predicate


def _divmod(P, value, divisor):
    if divisor == 1:
        return value, None
    quotient, remainder = P.fresh("r"), P.fresh("r")
    P(f"div.u32 {quotient},{value},{divisor}; rem.u32 {remainder},{value},{divisor};")
    return quotient, remainder


class Gather:
    """Operand whose element address and validity are computed per element.

    Subclasses supply ``row_state(P, row)`` (once per distinct tile row, row
    already clamped into range), ``k_state(P, k)`` (once per distinct K index
    per tile) and ``address(P, row_state, k_state) -> (byte offset reg, pred)``.
    """

    gathers = True
    batch_period = None
    k_chunk = None  # (chunk, total, splits), with split index taken from the logical batch

    def bind(self, P, batch, ridx, kidx, origin, slots, K, BK):
        self.P, self.K, self.BK, self.kidx, self.slots, self.batch = P, K, BK, kidx, slots, batch
        base = P.fresh("rd")
        P(f"ld.param.u64 {base},[{self.param}];")
        if batch is not None and self.batch_period is not None:
            self.batch, batch = _divmod(P, batch, self.batch_period)
        if batch is not None and self.batch_stride:
            wide, moved = P.fresh("rd"), P.fresh("rd")
            P(f"mul.wide.u32 {wide},{batch},{self.batch_stride*4}; add.u64 {moved},{base},{wide};")
            base = moved
        self.base = base
        self.rows = {}
        for dr, _ in slots:
            if dr not in self.rows:
                row = P.fresh("r")
                P(f"add.u32 {row},{origin},{ridx};")
                if dr:
                    shifted = P.fresh("r")
                    P(f"add.u32 {shifted},{row},{dr};")
                    row = shifted
                clamped = P.fresh("r")
                P(f"min.u32 {clamped},{row},{self.extent-1};")
                self.rows[dr] = self.row_state(P, clamped)

    def load_tile(self, k0, dst):
        P, K, BK = self.P, self.K, self.BK
        ks = {}
        for s, (dr, dk) in enumerate(self.slots):
            if dk not in ks:
                k = self.kidx
                if k0 is not None:
                    k = P.fresh("r")
                    P(f"add.u32 {k},{self.kidx},{k0};")
                if dk:
                    shifted = P.fresh("r")
                    P(f"add.u32 {shifted},{k},{dk};")
                    k = shifted
                inside = None
                if K % BK:
                    inside = P.fresh("p")
                    P(f"setp.lt.u32 {inside},{k},{K};")
                if self.k_chunk is not None:
                    chunk, total, splits = self.k_chunk
                    absolute = P.fresh("r")
                    P(f"mad.lo.u32 {absolute},{self.batch},{chunk},{k};")
                    k = absolute
                    if chunk * splits != total or K % BK:
                        inside = _both(P, inside, _in_range(P, k, total))
                ks[dk] = (self.k_state(P, k), inside)
            state, inside = ks[dk]
            offset, valid = self.address(P, self.rows[dr], state)
            if inside is not None:
                if valid is None:
                    valid = inside
                else:
                    both = P.fresh("p")
                    P(f"and.pred {both},{valid},{inside};")
                    valid = both
            wide, address = P.fresh("rd"), P.fresh("rd")
            P(f"mul.wide.u32 {wide},{offset},4; add.u64 {address},{self.base},{wide};")
            if valid is None:
                P(f"ld.global.f32 {dst[s]},[{address}];")
            else:
                P(f"mov.f32 {dst[s]},0f00000000;", f"@{valid} ld.global.f32 {dst[s]},[{address}];")


def _in_range(P, value, bound):
    predicate = P.fresh("p")
    P(f"setp.lt.u32 {predicate},{value},{bound};")  # negative int32 values fail as unsigned
    return predicate


def _both(P, a, b):
    if a is None:
        return b
    both = P.fresh("p")
    P(f"and.pred {both},{a},{b};")
    return both


def tiled_gemm(name, batch, M, N, K, A, B, *, tile=None, params, bias=None, bias_groups=1, vector_loads=False,
               scale=None, causal=False):
    """Register-tiled FP32 GEMM ``C[b] = A[b] (M x K) * B[b]^T (N x K)``.

    ``A`` and ``B`` gather operand tiles (row = M or N index, k = K index);
    the output is row-major [batch, M, N]. ``bias`` is ``(param, "row"|"col")``.
    Global loads of the next K tile are issued before the math of the current
    one, and shared-memory fragments are software pipelined one step ahead.
    PTX is single-assignment wherever a value is not loop carried, so the OA
    selector binds vector loads and addresses without copies.
    """
    tile = tile or choose_tile(batch, M, N)
    BM, BN, BK, TM, TN = GEMM_TILES[tile]
    T = (BM // TM) * (BN // TN)
    TX = BN // TN
    VM, VN = min(TM, 4), min(TN, 4)
    GM, GN = TM // VM, TN // VN
    LDA, LDB = BM + PAD, BN + PAD
    a_bytes, b_bytes = BK * LDA * 4, BK * LDB * 4
    grid_x, grid_y = math.ceil(N / BN), math.ceil(M / BM)
    flatten_batch = batch > 65535 and any(
        getattr(operand, "batch_period", None) is not None for operand in (A, B))
    P = _Ptx()

    def unpack_block_x(col, row):
        block, tile_index = P.fresh("r"), P.fresh("r")
        P(f"mov.u32 {block},%ctaid.x; div.u32 %r6,{block},{grid_x*grid_y};",
          f"rem.u32 {tile_index},{block},{grid_x*grid_y};",
          f"div.u32 {row},{tile_index},{grid_x}; rem.u32 {col},{tile_index},{grid_x};")

    P(f".visible .entry {name}({','.join(f'.param .u64 {x}' for x in params)}) {{",
      ".reg .b32 %r<1024>; .reg .b64 %rd<512>; .reg .f32 %f<2560>; .reg .pred %p<256>;",
      f".shared .align 16 .b8 smem[{a_bytes + b_bytes}];")
    if flatten_batch:
        P("mov.u32 %r0,%tid.x;")
        unpack_block_x("%r1", "%r2")
    else:
        P("mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ctaid.y;")
    P(
      f"mul.lo.u32 %r3,%r2,{BM}; mul.lo.u32 %r4,%r1,{BN};",  # row0, col0
      "mov.u32 %r5,smem;")
    batch_reg = None
    if batch > 1:
        if not flatten_batch:
            P("mov.u32 %r6,%ctaid.z;")
        batch_reg = "%r6"

    # Each operand tile is R x BK (R = BM or BN), stored transposed in shared
    # memory as [BK][R + PAD]. Thread t loads R*BK/T elements. Rows beyond the
    # matrix are clamped (they only feed unstored outputs); K beyond K is
    # zero-filled.
    stores = []
    for which, (operand, R, origin, sbase, ld) in enumerate(((A, BM, "%r3", 0, LDA), (B, BN, "%r4", a_bytes, LDB))):
        count = R * BK // T
        reg = 10 + which * 10
        aligned_layout = (vector_loads and isinstance(operand, Strided) and operand.ks == 1
                          and operand.rs % 4 == 0 and operand.sb % 4 == 0
                          and BK >= 4 and K % BK == 0 and count % 4 == 0)
        if isinstance(operand, Strided):
            operand.load_width = 4 if aligned_layout else 1
        if aligned_layout:
            groups = BK // 4
            P(f"and.b32 %r{reg},%r0,{groups-1}; shl.b32 %r{reg},%r{reg},2;",
              f"shr.u32 %r{reg+1},%r0,{int(math.log2(groups))};")
            slots = [((T // groups) * s, dk) for s in range(count // 4) for dk in range(4)]
        elif operand.row_fast:
            P(f"and.b32 %r{reg+1},%r0,{R-1}; shr.u32 %r{reg},%r0,{int(math.log2(R))};")
            slots = [(0, (T // R) * s) for s in range(count)]
        else:
            P(f"and.b32 %r{reg},%r0,{BK-1}; shr.u32 %r{reg+1},%r0,{int(math.log2(BK))};")
            slots = [((T // BK) * s, 0) for s in range(count)]
        P(f"mad.lo.u32 %r{reg+2},%r{reg},{ld},%r{reg+1}; shl.b32 %r{reg+3},%r{reg+2},2;",
          f"add.u32 %r{reg+4},%r{reg+3},%r5;")
        store = f"%r{reg+4}"
        if sbase:
            P(f"add.u32 %r{reg+5},%r{reg+4},{sbase};")
            store = f"%r{reg+5}"
        operand.bind(P, batch_reg, f"%r{reg+1}", f"%r{reg}", origin, slots, K, BK)
        stores.append((store, [(dr + dk * ld) * 4 for dr, dk in slots]))

    stage = [[f"%f{448+which*8+s}" for s in range(len(offsets))] for which, (_, offsets) in enumerate(stores)]
    acc = [[f"%f{i*TN+j}" for j in range(TN)] for i in range(TM)]
    P(*[f"mov.f32 {acc[i][j]},0f00000000;" for i in range(TM) for j in range(TN)])
    if causal:
        P(f"add.u32 %r30,%r3,{BM}; setp.ge.u32 %p2,%r4,%r30; @%p2 bra gemm_epilogue;")
    # Fragment bases: A rows ty*VM (+ group * BM/GM), B cols tx*VN (+ group * BN/GN).
    P(f"and.b32 %r30,%r0,{TX-1}; shr.u32 %r31,%r0,{int(math.log2(TX))};",
      f"mad.lo.u32 %r32,%r31,{VM*4},%r5;",
      f"mad.lo.u32 %r33,%r30,{VN*4},%r5; add.u32 %r34,%r33,{a_bytes};",
      "mov.u32 %r35,0;")
    A.load_tile(None, stage[0])
    B.load_tile(None, stage[1])
    if K > BK:
        P("gemm_loop:")
    for (store, offsets), registers in zip(stores, stage):
        P(*[f"st.shared.f32 [{store}+{offset}],{value};" for offset, value in zip(offsets, registers)])
    P("bar.sync 0;")
    if K > BK:
        # The K offset is uniform across the block. Skip both operands' loads
        # on the last tile, including gathers used by convolution gradients.
        P(f"add.u32 %r35,%r35,{BK}; setp.lt.u32 %p1,%r35,{K};",
          "@!%p1 bra gemm_compute;")
        A.load_tile("%r35", stage[0])
        B.load_tile("%r35", stage[1])
        P("gemm_compute:")

    def vec_load(regs, base_reg, offset):
        width = {4: ".v4", 2: ".v2", 1: ""}[len(regs)]
        target = "{" + ",".join(regs) + "}" if len(regs) > 1 else regs[0]
        P(f"ld.shared{width}.f32 {target},[{base_reg}+{offset}];")

    # Fragments are software pipelined: step kk+1 is read from shared memory
    # before the FMAs of step kk, so shared-memory latency overlaps math.
    def fragments(kk):
        first = 64 + kk * (TM + TN)
        afr = [f"%f{first+i}" for i in range(TM)]
        bfr = [f"%f{first+TM+j}" for j in range(TN)]
        for g in range(GM):
            vec_load(afr[g*VM:(g+1)*VM], "%r32", (kk * LDA + g * (BM // GM)) * 4)
        for g in range(GN):
            vec_load(bfr[g*VN:(g+1)*VN], "%r34", (kk * LDB + g * (BN // GN)) * 4)
        return afr, bfr

    current = fragments(0)
    for kk in range(BK):
        following = fragments(kk + 1) if kk + 1 < BK else None
        afr, bfr = current
        P(*[f"fma.rn.f32 {acc[i][j]},{afr[i]},{bfr[j]},{acc[i][j]};" for i in range(TM) for j in range(TN)])
        current = following
    if K > BK:
        P("bar.sync 0;", "@%p1 bra gemm_loop;")

    # Epilogue: rows row0 + ty*VM + g*BM/GM + v, cols col0 + tx*VN + g*BN/GN + v.
    # Recompute CTA/thread coordinates here so %r3, %r4, %r6, %r30, %r31 are not
    # live across gemm_loop, keeping 128x128 FP32 GEMM within 128 registers (2 CTAs/SM).
    if causal:
        P("gemm_epilogue:")
    tid, bx, by = P.fresh("r"), P.fresh("r"), P.fresh("r")
    row0, col0, tx, ty = P.fresh("r"), P.fresh("r"), P.fresh("r"), P.fresh("r")
    if flatten_batch:
        P(f"mov.u32 {tid},%tid.x;")
        unpack_block_x(bx, by)
    else:
        P(f"mov.u32 {tid},%tid.x; mov.u32 {bx},%ctaid.x; mov.u32 {by},%ctaid.y;")
    P(
      f"mul.lo.u32 {row0},{by},{BM}; mul.lo.u32 {col0},{bx},{BN};",
      f"and.b32 {tx},{tid},{TX-1}; shr.u32 {ty},{tid},{int(math.log2(TX))};")
    output = "%rd3"
    P("ld.param.u64 %rd3,[output];")
    if batch > 1:
        breg = "%r6" if (flatten_batch or getattr(A, "k_chunk", None) or getattr(B, "k_chunk", None)) else P.fresh("r")
        if breg != "%r6":
            P(f"mov.u32 {breg},%ctaid.z;")
        P(f"mul.wide.u32 %rd8,{breg},{M*N*4}; add.u64 %rd9,%rd3,%rd8;")
        output = "%rd9"
    P(f"mad.lo.u32 %r36,{ty},{VM},{row0}; mad.lo.u32 %r37,{tx},{VN},{col0};",
      f"mad.lo.u32 %r38,%r36,{N},%r37; mul.wide.u32 %rd4,%r38,4; add.u64 %rd150,%rd4,{output};")
    for g in range(1, GM):
        # A separate wide multiply per row group keeps each pointer a single
        # IMAD.WIDE (an add.u64 of an immediate splits into a carry pair).
        P(f"add.u32 %r{40+g},%r38,{g*(BM//GM)*N}; mul.wide.u32 %rd{40+g},%r{40+g},4;",
          f"add.u64 %rd{150+g},%rd{40+g},{output};")
    full_m, full_n = M % BM == 0, N % BN == 0
    col_offsets = [g * (BN // GN) + v for g in range(GN) for v in range(VN)]
    row_offsets = [g * (BM // GM) + v for g in range(GM) for v in range(VM)]
    biases = {}
    if bias is not None:
        param, axis = bias
        P(f"ld.param.u64 %rd2,[{param}];")
        if bias_groups > 1:
            _, group = _divmod(P, breg, bias_groups)
            base = P.fresh("rd")
            P(f"mul.wide.u32 {base},{group},{M*4}; add.u64 %rd2,%rd2,{base};")
        index, offsets, extent, full = (("%r37", col_offsets, N, full_n) if axis == "col" else
                                        ("%r36", row_offsets, M, full_m))
        P(f"mul.wide.u32 %rd5,{index},4; add.u64 %rd49,%rd5,%rd2;")
        for j, offset in enumerate(offsets):
            if full:
                P(f"ld.global.f32 %f{480+j},[%rd49+{offset*4}];")
            else:
                P(f"add.u32 %r39,{index},{offset}; setp.lt.u32 %p2,%r39,{extent};",
                  f"mov.f32 %f{480+j},0f00000000; @%p2 ld.global.f32 %f{480+j},[%rd49+{offset*4}];")
            biases[j] = f"%f{480+j}"
    for i, ro in enumerate(row_offsets):
        if not full_m:
            P(f"add.u32 %r60,%r36,{ro}; setp.lt.u32 %p3,%r60,{M};")
        elif causal:
            P(f"add.u32 %r60,%r36,{ro};")
        for j, co in enumerate(col_offsets):
            value = acc[i][j]
            if bias is not None:
                P(f"add.rn.f32 {value},{value},{biases[j if bias[1] == 'col' else i]};")
            if scale is not None:
                P(f"mul.rn.f32 {value},{value},{scale};")
            if causal:
                P(f"add.u32 %r39,%r37,{co}; setp.gt.u32 %p2,%r39,%r60; @%p2 mov.f32 {value},0f00000000;")
            g, v = divmod(ro, BM // GM)
            address = f"[%rd{150+g}+{(v*N + co)*4}]"
            if full_m and full_n:
                P(f"st.global.f32 {address},{value};")
            elif full_n:
                P(f"@%p3 st.global.f32 {address},{value};")
            else:
                if causal:
                    P(f"setp.lt.u32 %p2,%r39,{N};")
                else:
                    P(f"add.u32 %r39,%r37,{co}; setp.lt.u32 %p2,%r39,{N};")
                if not full_m:
                    P("and.pred %p2,%p2,%p3;")
                P(f"@%p2 st.global.f32 {address},{value};")
    P("ret;", "}")
    grid = (grid_x * grid_y * batch, 1, 1) if flatten_batch else (grid_x, grid_y, batch)
    if grid[1] > 65535 or grid[2] > 65535:
        raise ValueError("matrix product exceeds CUDA grid-y/z limits")
    return "\n".join(P.lines) + "\n", grid, T


def gemm(base, tile=None):
    """linear / bmm and their gradients as one register-tiled GEMM."""
    batch, M, N, K, (ar, ak, sa), (bc, bk, sb), (ia, ib) = matrix_contract(base)
    tile = tile or base.attrs.get("forward_tile") or choose_tile(batch, M, N)
    sig = {"baseline": base.signature, "implementation": "register_tiled_fma", "tile": tile}
    name = "oa_gemm_" + hashlib.sha256(canonical(sig)).hexdigest()[:20]
    params = [f"a{i}" for i in range(len(base.inputs))] + ["output"]
    ptx, grid, threads = tiled_gemm(name, batch, M, N, K, Strided(f"a{ia}", ar, ak, sa, M),
                                    Strided(f"a{ib}", bc, bk, sb, N), tile=tile, params=params,
                                    bias=("a2", "col") if len(base.inputs) == 3 else None,
                                    vector_loads=base.attrs.get("vector_loads", False))
    return replace(base, name=name, ptx=ptx, grid=grid, threads=threads)


# ---------------------------------------------------------------------------
# Reductions. All are deterministic: a fixed lane-strided partial order, a
# fixed butterfly tree and (for multi-warp CTAs) an in-order warp combine.

_BFLY = (16, 8, 4, 2, 1)


def _named(base, implementation, **extra):
    sig = {"baseline": base.signature, "implementation": implementation, **extra}
    return f"oa_{implementation}_" + hashlib.sha256(canonical(sig)).hexdigest()[:16]


def _warp_tree(L, reg, tmp):
    for delta in _BFLY:
        L.append(f"shfl.sync.bfly.b32 {tmp},{reg},{delta},31,0xffffffff; add.rn.f32 {reg},{reg},{tmp};")


def block_sum(base, count, term="x", scale=1.0, threads=None, *, rows=1, row_span=None):
    """One CTA reduces each row of ``count`` terms. The term is x or (x-y)^2.

    The CTA is sized to about four terms per thread (32..1024 threads).
    A row may be a single contiguous span or a series of equal spans from
    a packed [batch, rows, row_span] tensor.
    """
    if threads is None:
        threads = min(1024, max(32, 1 << max(0, math.ceil(count / 4) - 1).bit_length()))
    warps = threads // 32
    name = _named(base, "block_sum", term=term, threads=threads)
    nin = 2 if term == "sqdiff" else 1
    params = [f".param .u64 a{i}" for i in range(len(base.inputs))] + [".param .u64 output"]
    L = [f".visible .entry {name}({','.join(params)}) {{",
         ".reg .b32 %r<12>; .reg .b64 %rd<8>; .reg .f32 %f<8>; .reg .pred %p<4>;",
         f".shared .align 4 .b8 partials[{warps*4}];"]
    L += [f"ld.param.u64 %rd{i},[a{i}];" for i in range(nin)]
    if rows > 1:
        L += ["mov.u32 %r6,%ctaid.x;", f"mul.wide.u32 %rd7,%r6,{(row_span or count)*4};"]
        L += [f"add.u64 %rd{i},%rd{i},%rd7;" for i in range(nin)]
    L += ["ld.param.u64 %rd3,[output];", "mov.u32 %r0,%tid.x; mov.u32 %r1,%r0; mov.f32 %f0,0f00000000;",
          "sum_loop:", f"setp.ge.u32 %p0,%r1,{count}; @%p0 bra sum_done;"]
    term_index = "%r1"
    if row_span is not None:
        L += [f"div.u32 %r8,%r1,{row_span}; rem.u32 %r9,%r1,{row_span};",
              f"mad.lo.u32 %r9,%r8,{rows*row_span},%r9;"]
        term_index = "%r9"
    L += [f"mul.wide.u32 %rd4,{term_index},4; add.u64 %rd5,%rd0,%rd4; ld.global.f32 %f1,[%rd5];"]
    if term == "sqdiff":
        L += ["add.u64 %rd6,%rd1,%rd4; ld.global.f32 %f2,[%rd6];",
              "sub.rn.f32 %f1,%f1,%f2; mul.rn.f32 %f1,%f1,%f1;"]
    L += ["add.rn.f32 %f0,%f0,%f1;", f"add.u32 %r1,%r1,{threads}; bra sum_loop;", "sum_done:"]
    _warp_tree(L, "%f0", "%f1")
    L += ["and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5; mov.u32 %r4,partials; mad.lo.u32 %r5,%r3,4,%r4;",
          "setp.eq.u32 %p1,%r2,0; @%p1 st.shared.f32 [%r5],%f0; bar.sync 0;",
          "setp.ne.u32 %p2,%r3,0; @%p2 bra done;",
          f"setp.lt.u32 %p1,%r2,{warps}; mad.lo.u32 %r5,%r2,4,%r4; mov.f32 %f0,0f00000000;",
          "@%p1 ld.shared.f32 %f0,[%r5];"]
    _warp_tree(L, "%f0", "%f1")
    if scale != 1.0:
        L.append(f"mul.rn.f32 %f0,%f0,{_f(scale)};")
    if rows > 1:
        L += ["mov.u32 %r6,%ctaid.x; mul.wide.u32 %rd7,%r6,4; add.u64 %rd3,%rd3,%rd7;"]
    L += ["setp.eq.u32 %p1,%r0,0; @%p1 st.global.f32 [%rd3],%f0;", "done:", "ret;", "}"]
    return replace(base, name=name, ptx="\n".join(L) + "\n", grid=(rows, 1, 1), threads=threads)


def column_sum(base, rows, cols, warps=8, product=False):
    """[rows, cols] -> [cols]; lanes own columns (coalesced), warps split rows.

    With ``product`` the terms are a0*a1 (both [rows, cols]).
    """
    threads = 32 * warps
    name = _named(base, "column_sum", warps=warps, product=product)
    params = ".param .u64 a0,.param .u64 a1," if product else ".param .u64 a0,"
    L = [f".visible .entry {name}({params}.param .u64 output) {{",
         ".reg .b32 %r<12>; .reg .b64 %rd<6>; .reg .f32 %f<4>; .reg .pred %p<4>;",
         f".shared .align 4 .b8 partials[{threads*4}];",
         "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd1,[output];",
         *(["ld.param.u64 %rd5,[a1];"] if product else []),
         "mov.u32 %r0,%tid.x; and.b32 %r1,%r0,31; shr.u32 %r2,%r0,5;",
         "mov.u32 %r3,%ctaid.x; mad.lo.u32 %r3,%r3,32,%r1;",
         f"setp.lt.u32 %p1,%r3,{cols}; min.u32 %r9,%r3,{cols-1};",
         "mov.u32 %r4,%r2; mov.f32 %f0,0f00000000;",
         "col_loop:", f"setp.ge.u32 %p0,%r4,{rows}; @%p0 bra col_done;",
         f"mad.lo.u32 %r5,%r4,{cols},%r9; mul.wide.u32 %rd2,%r5,4; add.u64 %rd3,%rd0,%rd2;",
         "ld.global.f32 %f1,[%rd3];",
         *(["add.u64 %rd4,%rd5,%rd2; ld.global.f32 %f2,[%rd4]; mul.rn.f32 %f1,%f1,%f2;"] if product else []),
         "add.rn.f32 %f0,%f0,%f1;",
         f"add.u32 %r4,%r4,{warps}; bra col_loop;",
         "col_done:", "mov.u32 %r6,partials; shl.b32 %r7,%r0,2; add.u32 %r7,%r6,%r7;",
         "st.shared.f32 [%r7],%f0; bar.sync 0;",
         "setp.ne.u32 %p2,%r2,0; @%p2 bra done;",
         "mov.f32 %f0,0f00000000; mad.lo.u32 %r7,%r1,4,%r6;"]
    for w in range(warps):
        L.append(f"ld.shared.f32 %f1,[%r7+{w*128}]; add.rn.f32 %f0,%f0,%f1;")
    L += ["mul.wide.u32 %rd2,%r3,4; add.u64 %rd3,%rd1,%rd2;", "@%p1 st.global.f32 [%rd3],%f0;",
          "done:", "ret;", "}"]
    return replace(base, name=name, ptx="\n".join(L) + "\n", grid=(math.ceil(cols / 32), 1, 1), threads=threads)


def warp_sum(base, outputs, terms, offset, scale=1.0):
    """One warp per output; ``offset(L, out_reg, term_reg, dst)`` emits the
    element index of term t for output o. Lanes stride over terms."""
    name = _named(base, "warp_sum", scale=scale)
    L = [f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
         ".reg .b32 %r<40>; .reg .b64 %rd<6>; .reg .f32 %f<4>; .reg .pred %p<4>;",
         "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd1,[output];",
         "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;",
         f"mad.lo.u32 %r4,%r1,4,%r3; setp.ge.u32 %p0,%r4,{outputs}; @%p0 bra done;",
         "mov.u32 %r5,%r2; mov.f32 %f0,0f00000000;", "warp_loop:",
         f"setp.ge.u32 %p1,%r5,{terms}; @%p1 bra warp_done;"]
    offset(L, "%r4", "%r5", "%r6")
    L += ["mul.wide.u32 %rd2,%r6,4; add.u64 %rd3,%rd0,%rd2; ld.global.f32 %f1,[%rd3];",
          "add.rn.f32 %f0,%f0,%f1; add.u32 %r5,%r5,32; bra warp_loop;", "warp_done:"]
    _warp_tree(L, "%f0", "%f1")
    if scale != 1.0:
        L.append(f"mul.rn.f32 %f0,%f0,{_f(scale)};")
    L += ["setp.ne.u32 %p0,%r2,0; @%p0 bra done;",
          "mul.wide.u32 %rd4,%r4,4; add.u64 %rd5,%rd1,%rd4; st.global.f32 [%rd5],%f0;",
          "done:", "ret;", "}"]
    return replace(base, name=name, ptx="\n".join(L) + "\n", grid=(math.ceil(outputs / 4), 1, 1), threads=128)


def _decompose(L, src, dims, strides, dst, tmp="%r30"):
    """dst = sum(coordinate_a(src over dims) * strides[a]) using constant divisors."""
    L.append(f"mov.u32 {dst},0;")
    for axis, (dim, stride) in enumerate(zip(dims, strides)):
        inner = math.prod(dims[axis+1:])
        if dim == 1:
            continue
        if inner == 1:
            L.append(f"rem.u32 {tmp},{src},{dim};" if axis else f"mov.u32 {tmp},{src};")
        elif axis == 0:
            L.append(f"div.u32 {tmp},{src},{inner};")
        else:
            L.append(f"div.u32 {tmp},{src},{inner}; rem.u32 {tmp},{tmp},{dim};")
        L.append(f"mad.lo.u32 {dst},{tmp},{stride},{dst};")


def sum_to(base):
    """Select a parallel reduction for a broadcast-inverse ``sum_to``."""
    full, out = base.inputs[0], base.output
    padded = (1,) * (len(full) - len(out)) + tuple(out)
    reduced = [a for a, (f, o) in enumerate(zip(full, padded)) if o == 1 and f != 1]
    kept = [a for a, f in enumerate(full) if f != 1 and a not in reduced]
    terms = math.prod(full[a] for a in reduced)
    outputs = math.prod(out)
    if terms < 8:
        return base
    if outputs == 1:
        return block_sum(base, math.prod(full))
    if not kept or max(reduced) < min(kept):
        return column_sum(base, terms, outputs)
    if terms >= 4096 and all(axis not in reduced for axis in range(kept[0], kept[-1] + 1)):
        span = math.prod(full[kept[-1] + 1:])
        if span == terms:
            return block_sum(base, terms, threads=256, rows=outputs)
        if span >= 32:
            return block_sum(base, terms, threads=256, rows=outputs, row_span=span)
    strides = [math.prod(full[a+1:]) for a in range(len(full))]
    kdims, kstr = [full[a] for a in kept], [strides[a] for a in kept]
    rdims, rstr = [full[a] for a in reduced], [strides[a] for a in reduced]
    if min(reduced) > max(kept):
        def offset(L, o, t, dst):
            L.append(f"mad.lo.u32 {dst},{o},{terms},{t};")
    else:
        def offset(L, o, t, dst):
            _decompose(L, o, kdims, kstr, "%r7")
            _decompose(L, t, rdims, rstr, dst)
            L.append(f"add.u32 {dst},{dst},%r7;")
    return warp_sum(base, outputs, terms, offset)


def embedding_grad(base):
    """dW[v, :] = sum over tokens t with idx[t] == v of dY[t, :], in token order.

    One warp per vocabulary row. Each 32-token chunk is matched in parallel and
    the matching tokens are then visited in order through index shuffles.
    """
    tokens = math.prod(base.inputs[0])
    vocab, width = base.output
    chunks = math.ceil(width / 32)
    name = _named(base, "embedding_grad")
    L = [f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output) {{",
         ".reg .b32 %r<24>; .reg .b64 %rd<12>; .reg .f32 %f<40>; .reg .pred %p<6>;",
         "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd1,[a1]; ld.param.u64 %rd2,[output];",
         "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;",
         f"mad.lo.u32 %r4,%r1,4,%r3; setp.ge.u32 %p0,%r4,{vocab}; @%p0 bra done;"]
    L += [f"mov.f32 %f{c},0f00000000;" for c in range(chunks)]
    L += ["mov.u32 %r5,0;", "chunk_loop:",
          "add.u32 %r6,%r5,%r2; mov.u32 %r7,0;", f"setp.lt.u32 %p1,%r6,{tokens};",
          "mul.wide.u32 %rd3,%r6,8; add.u64 %rd4,%rd0,%rd3; mov.u64 %rd5,0;",
          "@%p1 ld.global.u64 %rd5,[%rd4];", "cvt.u32.u64 %r8,%rd5;",
          "setp.eq.u32 %p2,%r8,%r4; and.pred %p2,%p2,%p1; selp.u32 %r7,1,0,%p2;",
          "mov.u32 %r9,0;", "lane_loop:",
          "shfl.sync.idx.b32 %r10,%r7,%r9,31,0xffffffff;",
          "setp.eq.u32 %p3,%r10,0; @%p3 bra lane_next;",
          "add.u32 %r11,%r5,%r9;", f"mul.lo.u32 %r12,%r11,{width}; add.u32 %r12,%r12,%r2;",
          "mul.wide.u32 %rd6,%r12,4; add.u64 %rd7,%rd1,%rd6;"]
    for c in range(chunks):
        if (c + 1) * 32 > width:
            L += [f"add.u32 %r13,%r2,{c*32}; setp.lt.u32 %p4,%r13,{width};",
                  f"mov.f32 %f32,0f00000000; @%p4 ld.global.f32 %f32,[%rd7+{c*128}];"]
        else:
            L.append(f"ld.global.f32 %f32,[%rd7+{c*128}];")
        L.append(f"add.rn.f32 %f{c},%f{c},%f32;")
    L += ["lane_next:", "add.u32 %r9,%r9,1; setp.lt.u32 %p3,%r9,32; @%p3 bra lane_loop;",
          f"add.u32 %r5,%r5,32; setp.lt.u32 %p1,%r5,{tokens}; @%p1 bra chunk_loop;",
          f"mul.lo.u32 %r14,%r4,{width}; add.u32 %r14,%r14,%r2;",
          "mul.wide.u32 %rd8,%r14,4; add.u64 %rd9,%rd2,%rd8;"]
    for c in range(chunks):
        if (c + 1) * 32 > width:
            L += [f"add.u32 %r13,%r2,{c*32}; setp.lt.u32 %p4,%r13,{width};",
                  f"@%p4 st.global.f32 [%rd9+{c*128}],%f{c};"]
        else:
            L.append(f"st.global.f32 [%rd9+{c*128}],%f{c};")
    L += ["done:", "ret;", "}"]
    return replace(base, name=name, ptx="\n".join(L) + "\n", grid=(math.ceil(vocab / 4), 1, 1), threads=128)


WIDE_ROW_OPS = frozenset({"softmax", "softmax_backward", "masked_softmax", "layernorm", "layernorm_backward"})


def wide_rows(base, *, epsilon=None, causal_length=None, mask_shape=None, threads=512):
    """One CTA per row for rows wider than one warp's registers (> 1024).

    Threads stride the row and every pass re-reads it (rows stay L2
    resident). Block reductions combine warp partials in a fixed order, so
    results are deterministic. Arithmetic mirrors the warp-per-row kernels:
    softmax subtracts the row max and uses ex2/rcp approximations; LayerNorm
    shifts by the row's first element before the two-pass mean/variance.
    """
    op = base.op
    out = base.output
    width, rows = out[-1], math.prod(out[:-1])
    warps = threads // 32
    name = _named(base, "wide_rows", threads=threads)
    two = op in ("softmax_backward", "layernorm_backward") or mask_shape is not None
    params = [f".param .u64 a{i}" for i in range(2 if two else 1)] + [".param .u64 output"]
    L = [f".visible .entry {name}({','.join(params)}) {{",
         ".reg .b32 %r<40>; .reg .b64 %rd<16>; .reg .f32 %f<40>; .reg .pred %p<8>;",
         f".shared .align 4 .b8 partials[{warps * 4}];",
         "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd2,[output];",
         "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;",
         "mov.u32 %r4,partials; mad.lo.u32 %r6,%r3,4,%r4; setp.eq.u32 %p1,%r2,0;",
         f"mul.wide.u32 %rd3,%r1,{width * 4}; add.u64 %rd4,%rd0,%rd3; add.u64 %rd6,%rd2,%rd3;"]
    if two:
        L += ["ld.param.u64 %rd1,[a1];"]
        if mask_shape is None:
            L += ["add.u64 %rd5,%rd1,%rd3;"]
    labels = iter(range(1000))

    def loop(body):
        label = f"pass{next(labels)}"
        L.extend(["mov.u32 %r5,%r0;", f"{label}:", f"setp.ge.u32 %p0,%r5,{width}; @%p0 bra {label}_end;",
                  "mul.wide.u32 %rd7,%r5,4; add.u64 %rd8,%rd4,%rd7; add.u64 %rd10,%rd6,%rd7;"])
        if two and mask_shape is None:
            L.append("add.u64 %rd9,%rd5,%rd7;")
        body()
        L.extend([f"add.u32 %r5,%r5,{threads}; bra {label};", f"{label}_end:"])

    def reduce(kind, reg):
        for delta in _BFLY:
            L.append(f"shfl.sync.bfly.b32 %f39,{reg},{delta},31,0xffffffff; {kind}.f32 {reg},{reg},%f39;")
        L.extend([f"@%p1 st.shared.f32 [%r6],{reg};", "bar.sync 0;", f"ld.shared.f32 {reg},[%r4];"])
        for w in range(1, warps):
            L.append(f"ld.shared.f32 %f39,[%r4+{4 * w}]; {kind}.f32 {reg},{reg},%f39;")
        L.append("bar.sync 0;")

    def valid():
        """%p2 = element (row %r1, column %r5) participates in a masked softmax."""
        if causal_length is not None:
            L.append(f"rem.u32 %r7,%r1,{causal_length}; setp.le.u32 %p2,%r5,%r7;")
        elif mask_shape is not None:
            padded = (1,) * (len(out) - len(mask_shape)) + tuple(mask_shape)
            L.append(f"mad.lo.u32 %r8,%r1,{width},%r5; mov.u32 %r9,0;")
            for axis, dim in enumerate(out):
                if padded[axis] == 1:
                    continue
                stride, mask_stride = math.prod(out[axis + 1:]), math.prod(padded[axis + 1:])
                L.append(f"div.u32 %r10,%r8,{stride}; rem.u32 %r10,%r10,{dim}; mad.lo.u32 %r9,%r10,{mask_stride},%r9;")
            L.append("cvt.u64.u32 %rd11,%r9; add.u64 %rd11,%rd1,%rd11; ld.global.u8 %r11,[%rd11];"
                     " setp.ne.u32 %p2,%r11,0;")
        else:
            L.append("setp.eq.u32 %p2,%r0,%r0;")

    log2e = _f(math.log2(math.e))
    if op in ("softmax", "masked_softmax"):
        masked = op == "masked_softmax"

        def exp_term():
            L.append(f"ld.global.f32 %f1,[%rd8]; sub.rn.f32 %f1,%f1,%f0; mul.rn.f32 %f1,%f1,{log2e};"
                     " ex2.approx.ftz.f32 %f1,%f1;")
            if masked:
                valid()
                L.append("@!%p2 mov.f32 %f1,0f00000000;")

        def maximum():
            L.append("ld.global.f32 %f1,[%rd8];")
            if masked:
                valid()
                L.append("@!%p2 mov.f32 %f1,0fff800000;")
            L.append("max.f32 %f0,%f0,%f1;")
        L.append("mov.f32 %f0,0fff800000;")
        loop(maximum)
        reduce("max", "%f0")
        if masked:
            L.append("setp.eq.f32 %p3,%f0,0fff800000; @%p3 mov.f32 %f0,0f00000000;")
        L.append("mov.f32 %f2,0f00000000;")
        loop(lambda: (exp_term(), L.append("add.rn.f32 %f2,%f2,%f1;")))
        reduce("add", "%f2")
        if masked:
            L.append(f"max.f32 %f2,%f2,{_f(1e-30)};")
        L.append("rcp.approx.ftz.f32 %f3,%f2;")
        loop(lambda: (exp_term(), L.append("mul.rn.f32 %f1,%f1,%f3; st.global.f32 [%rd10],%f1;")))
    elif op == "softmax_backward":
        L.append("mov.f32 %f0,0f00000000;")
        loop(lambda: L.append("ld.global.f32 %f1,[%rd8]; ld.global.f32 %f2,[%rd9]; mul.rn.f32 %f1,%f1,%f2;"
                              " add.rn.f32 %f0,%f0,%f1;"))
        reduce("add", "%f0")
        loop(lambda: L.append("ld.global.f32 %f1,[%rd8]; ld.global.f32 %f2,[%rd9]; sub.rn.f32 %f1,%f1,%f0;"
                              " mul.rn.f32 %f1,%f1,%f2; st.global.f32 [%rd10],%f1;"))
    else:
        backward = op == "layernorm_backward"
        x = "%rd9" if backward else "%rd8"
        row = "%rd5" if backward else "%rd4"
        L.append(f"ld.global.f32 %f10,[{row}]; mov.f32 %f0,0f00000000;")

        def centered():
            L.append(f"ld.global.f32 %f1,[{x}]; sub.rn.f32 %f1,%f1,%f10; sub.rn.f32 %f1,%f1,%f11;")
        loop(lambda: L.append(f"ld.global.f32 %f1,[{x}]; sub.rn.f32 %f1,%f1,%f10; add.rn.f32 %f0,%f0,%f1;"))
        reduce("add", "%f0")
        L.append(f"mul.rn.f32 %f11,%f0,{_f(1 / width)}; mov.f32 %f2,0f00000000;")
        loop(lambda: (centered(), L.append("mul.rn.f32 %f1,%f1,%f1; add.rn.f32 %f2,%f2,%f1;")))
        reduce("add", "%f2")
        L.append(f"mul.rn.f32 %f2,%f2,{_f(1 / width)}; add.rn.f32 %f2,%f2,{_f(epsilon)};"
                 " rsqrt.approx.ftz.f32 %f12,%f2;")
        if not backward:
            loop(lambda: (centered(), L.append("mul.rn.f32 %f1,%f1,%f12; st.global.f32 [%rd10],%f1;")))
        else:
            L.append("mov.f32 %f3,0f00000000; mov.f32 %f4,0f00000000;")
            loop(lambda: (centered(), L.append("mul.rn.f32 %f1,%f1,%f12; ld.global.f32 %f5,[%rd8];"
                                               " add.rn.f32 %f3,%f3,%f5; mul.rn.f32 %f1,%f1,%f5;"
                                               " add.rn.f32 %f4,%f4,%f1;")))
            reduce("add", "%f3")
            reduce("add", "%f4")
            L.append(f"mul.rn.f32 %f3,%f3,{_f(1 / width)}; mul.rn.f32 %f4,%f4,{_f(1 / width)};")
            loop(lambda: (centered(), L.append("mul.rn.f32 %f1,%f1,%f12; ld.global.f32 %f5,[%rd8];"
                                               " mul.rn.f32 %f1,%f1,%f4; add.rn.f32 %f1,%f1,%f3;"
                                               " sub.rn.f32 %f1,%f5,%f1; mul.rn.f32 %f1,%f1,%f12;"
                                               " st.global.f32 [%rd10],%f1;")))
    L += ["ret;", "}"]
    return replace(base, name=name, ptx="\n".join(L) + "\n", grid=(rows, 1, 1), threads=threads)
