"""FP32 kernels for the native tensor graph route.

Simple elementwise operators are emitted here; matrix products and reductions
are delegated to the shape-general kernels in ``kernels_general``. Indexing
uses only constant divisors (no runtime division/remainder).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
from pathlib import Path

from .precision import BF16_MATH, FP16_MATH, MODEL_MATH_MODES, TF32X3_MATH


MAX_ELEMENTS = 1 << 28  # 1 GiB of FP32; element indices stay 32-bit, byte offsets 64-bit
OPS = frozenset({"linear", "linear_dx", "linear_dw", "bias_grad", "relu",
                 "relu_backward", "add", "mul", "copy", "detach", "transpose2d", "fill",
                 "sgd", "mse", "mse_grad", "softmax", "softmax_backward", "gelu", "gelu_backward"})


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def shape_of(spec, *, dtypes=("f32", "float32")):
    if not isinstance(spec, dict) or spec.get("dtype", "f32") not in dtypes:
        raise ValueError("native model tensors require f32 dtype")
    shape = spec.get("shape")
    if not isinstance(shape, (list, tuple)) or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError("tensor shapes require positive integer dimensions")
    if math.prod(shape) > MAX_ELEMENTS:
        raise ValueError(f"native model tensor exceeds {MAX_ELEMENTS} elements")
    return tuple(shape)


# masked_fill(mask, -inf) is the usual attention mask; JSON cannot hold infinities.
_INFINITE_FILLS = {"inf": "0f7F800000", "-inf": "0fFF800000"}


def _float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("scalar must be a finite FP32 number")
    try:
        raw = struct.pack(">f", value)
    except (OverflowError, struct.error):
        raise ValueError("scalar must fit finite FP32") from None
    if not math.isfinite(struct.unpack(">f", raw)[0]):
        raise ValueError("scalar must fit finite FP32")
    return "0f" + raw.hex()


@dataclass(frozen=True)
class KernelSpec:
    name: str
    op: str
    inputs: tuple[tuple[int, ...], ...]
    output: tuple[int, ...]
    attrs: dict
    grid: tuple[int, int, int]
    threads: int
    ptx: str

    @property
    def launch(self):
        return {"grid": list(self.grid), "threads": self.threads, "smem": 0}

    @property
    def signature(self):
        return {"op": self.op, "inputs": [list(x) for x in self.inputs],
                "output": list(self.output), "attrs": self.attrs}


def emit_kernel(op, inputs, output, attrs=None):
    """Validate a complete op contract and return deterministic supported PTX."""
    if op == "matrix_inverse":
        from .kernels_inverse import emit_matrix_inverse
        return emit_matrix_inverse(inputs, output, attrs)
    if op == "jacobi_svd":
        from .kernels_svd import emit_svd
        return emit_svd(inputs, output, attrs)
    if op in ("cumprod", "cumprod_backward"):
        from .kernels_scan import emit_cumprod
        return emit_cumprod(op, inputs, output, attrs)
    if op in ("mask_prefix_step", "masked_indices"):
        from .kernels_masked_select import emit_mask_kernel
        return emit_mask_kernel(op, inputs, output, attrs)
    if op == "boolean_guard":
        from .kernels_masked_select import emit_boolean_guard
        return emit_boolean_guard(inputs, output, attrs)
    if op in ("argsort_pass", "argsort_layout"):
        from .kernels_sort import emit_argsort_layout, emit_argsort_pass
        builder = emit_argsort_pass if op == "argsort_pass" else emit_argsort_layout
        return builder(inputs, output, attrs)
    if op in ("diagonal_embed", "diagonal_extract"):
        from .kernels_diagonal import emit_diagonal_kernel
        return emit_diagonal_kernel(op, inputs, output, attrs)
    from .kernels_decode_attention import DECODE_OPS, emit_decode_attention
    if op in DECODE_OPS:
        return emit_decode_attention(op, inputs, output, attrs)
    from .kernels_arg_extreme import ARG_EXTREME_OPS, emit_arg_extreme
    if op in ARG_EXTREME_OPS:
        return emit_arg_extreme(op, inputs, output, attrs)
    if op in ("mse_partials", "mse_finish"):
        from .kernels_mse import emit_mse_reduction
        return emit_mse_reduction(op, inputs, output, attrs)
    if op == "linear_gather":
        from .kernels_selected_linear import emit_selected_linear
        return emit_selected_linear(inputs, output, attrs)
    if op in ("nonfinite_tiles", "nonfinite_columns", "nonzero_rows", "linear_dx_selected", "linear_dw_selected",
              "linear_dw_expand", "bias_grad_expand", "shortlist_order", "linear_dx_compact",
              "shortlist_matrix_seeds", "shortlist_matrix_weights", "linear_dx_checked"):
        from .kernels_selected_backward import emit_selected_backward
        return emit_selected_backward(op, inputs, output, attrs)
    from .kernels_coverage import COVERAGE_OPS, emit_coverage_kernel, emit_wide_cross_entropy
    if op in ("ce_rows", "ce_grad") and inputs and len(inputs[0].get("shape",[]))>=2 and inputs[0]["shape"][-1]>1024:
        return emit_wide_cross_entropy(op,inputs,output,attrs)
    if op in COVERAGE_OPS:
        return emit_coverage_kernel(op, inputs, output, attrs)
    from .kernels_padding import PADDING_OPS, emit_padding_kernel
    if op in PADDING_OPS:
        return emit_padding_kernel(op, inputs, output, attrs)
    from .kernels_pointwise import POINTWISE_OPS, emit_pointwise_kernel
    if op in POINTWISE_OPS:
        return emit_pointwise_kernel(op, inputs, output, attrs)
    from .kernels_pool import POOL_OPS, emit_pool_kernel
    if op in POOL_OPS:
        return emit_pool_kernel(op, inputs, output, attrs)
    from .kernels_state import STATE_OPS, emit_state_kernel
    if op in STATE_OPS:
        return emit_state_kernel(op, inputs, output, attrs)
    from .kernels_ragged import RAGGED_OPS, emit_ragged_kernel
    if op in RAGGED_OPS:
        return emit_ragged_kernel(op, inputs, output, attrs)
    from .kernels_indexing import INDEXING_OPS, emit_indexing_kernel
    if op in INDEXING_OPS:
        return emit_indexing_kernel(op, inputs, output, attrs)
    from .kernels_semantics import SEMANTIC_OPS, emit_semantic_kernel
    if op in SEMANTIC_OPS:
        return emit_semantic_kernel(op, inputs, output, attrs)
    from .kernels_concat import CONCAT_OPS, emit_concat_kernel
    if op in CONCAT_OPS:
        return emit_concat_kernel(op, inputs, output, attrs)
    from .kernels_batched import BATCHED_OPS, emit_batched_kernel
    if op in BATCHED_OPS:
        return emit_batched_kernel(op, inputs, output, attrs)
    from .kernels_attention import ATTENTION_PRODUCTS, emit_attention_product
    if op in ATTENTION_PRODUCTS:
        return emit_attention_product(op, inputs, output, attrs)
    from .kernels_nn import NN_OPS, emit_nn_kernel
    if op in NN_OPS:
        return emit_nn_kernel(op,inputs,output,attrs)
    from .kernels_conv import CONV_OPS, emit_conv_kernel
    if op in CONV_OPS:
        return emit_conv_kernel(op, inputs, output, attrs)
    if op not in OPS:
        raise ValueError(f"unsupported native model operator: {op}")
    if op in ("copy", "detach"):
        in_dtype = inputs[0].get("dtype", "f32") if inputs else "f32"
        out_dtype = output.get("dtype", "f32")
        if in_dtype not in ("f32", "i64", "bool") or out_dtype != in_dtype:
            raise ValueError("copy requires matching f32, i64 or bool dtypes")
        shapes = (shape_of(inputs[0], dtypes=("f32", "i64", "bool")),)
        out = shape_of(output, dtypes=("f32", "i64", "bool"))
    else:
        in_dtype = out_dtype = "f32"
        shapes = tuple(shape_of(x) for x in inputs)
        out = shape_of(output)
    attrs = dict(attrs or {})
    # Shape keys are redundant graph annotations; dimensions are validated from
    # tensor metadata, never trusted as a replacement for those metadata.
    permitted = {"m", "n", "k", "input_shape", "output_shape"}
    if op == "linear":
        permitted.update(("forward_tile", "vector_loads"))
    if op in ("add", "mul"):
        permitted.add("scalar")
    if op == "fill":
        permitted.add("value")
    if op == "sgd":
        permitted.add("lr")
    if set(attrs) - permitted:
        raise ValueError(f"unsupported {op} attributes: {sorted(set(attrs)-permitted)}")
    count = math.prod(out)
    arity = {"linear": (2, 3), "linear_dx": (2,), "linear_dw": (2,),
             "bias_grad": (1,), "relu": (1,), "relu_backward": (2,),
             "add": (1, 2), "mul": (1, 2), "copy": (1,), "detach": (1,), "transpose2d": (1,),
             "fill": (0,), "sgd": (2,), "mse": (2,), "mse_grad": (2, 3)}[op]
    if len(shapes) not in arity:
        raise ValueError(f"{op} expects {arity} inputs")
    if op in ("add", "mul") and (len(shapes) == 1) != ("scalar" in attrs):
        raise ValueError(f"{op} needs two tensors or one tensor and scalar")
    if op in ("add", "mul", "relu", "relu_backward", "sgd"):
        if any(x != out for x in shapes):
            raise ValueError(f"{op} requires identical tensor shapes (broadcasting unsupported)")
    if op in ("copy", "detach") and math.prod(shapes[0]) != count:
        raise ValueError("copy/reshape must preserve the element count")
    if op == "transpose2d" and (len(shapes[0]) != 2 or out != shapes[0][::-1]):
        raise ValueError("transpose2d requires reversed rank-two shape")
    if op in ("mse", "mse_grad"):
        if shapes[0] != shapes[1] or (op == "mse" and count != 1):
            raise ValueError("MSE inputs must match and loss must be scalar")
        if op == "mse_grad" and (out != shapes[0] or (len(shapes) == 3 and math.prod(shapes[2]) != 1)):
            raise ValueError("MSE gradient needs matching output and scalar upstream")
    if op in ("linear", "linear_dx", "linear_dw"):
        if any(len(x) != 2 for x in shapes[:2]) or len(out) != 2:
            raise ValueError("linear kernels require rank-two matrices")
        if op == "linear":
            m, k = shapes[0]; n, kw = shapes[1]
            expected = (m, n)
            if kw != k or (len(shapes) == 3 and shapes[2] != (n,)):
                raise ValueError("linear weight/bias shape mismatch")
            tile = attrs.get("forward_tile")
            vector_loads = attrs.get("vector_loads", False)
            if ("forward_tile" in attrs and tile not in ("64x64", "16x32", "32x32x32")) or type(vector_loads) is not bool:
                raise ValueError("unsupported linear tile policy")
            if vector_loads:
                from .kernels_general import GEMM_TILES
                if tile not in ("64x64", "32x32x32") or k % GEMM_TILES[tile][2]:
                    raise ValueError("vector linear loads require a supported tile and K divisible by its depth")
        elif op == "linear_dx":
            m, n = shapes[0]; nw, k = shapes[1]; expected = (m, k)
            if n != nw:
                raise ValueError("linear_dx weight shape mismatch")
        else:
            m, n = shapes[0]; mx, k = shapes[1]; expected = (n, k)
            if m != mx:
                raise ValueError("linear_dw batch shape mismatch")
        if out != expected:
            raise ValueError(f"{op} output shape mismatch: expected {expected}")
        for key, value in (("m", m), ("n", n), ("k", k)):
            if key in attrs and attrs[key] != value:
                raise ValueError(f"{op} attribute {key} disagrees with tensor shapes")
    if op == "bias_grad" and (len(shapes[0]) != 2 or out != (shapes[0][1],)):
        raise ValueError("bias_grad expects [rows,width] -> [width]")
    for key in ("scalar", "value", "lr"):
        if key in attrs and not (key == "value" and attrs[key] in _INFINITE_FILLS):
            _float(attrs[key])
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    if op in ("copy", "detach") and in_dtype != "f32":
        signature["dtype"] = in_dtype
    if op in ("linear", "linear_dx", "linear_dw", "bias_grad", "mse"):
        # Matrix products and reductions use the shape-general kernels; the
        # stub only carries the validated contract (names derive from it).
        from .kernels_general import block_sum, column_sum, gemm
        stub = KernelSpec("", op, shapes, out, attrs, (1, 1, 1), 1, "")
        if op == "mse":
            return block_sum(stub, math.prod(shapes[0]), "sqdiff", 1 / math.prod(shapes[0]))
        return column_sum(stub, *shapes[0]) if op == "bias_grad" else gemm(stub)
    name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    params = [f".param .u64 a{i}" for i in range(len(shapes))] + [".param .u64 output"]
    if op == "sgd":
        params.append(".param .f32 rate")
    lines = [f".visible .entry {name}({','.join(params)}) {{",
             ".reg .b32 %r<16>; .reg .b64 %d<16>; .reg .f32 %f<8>; .reg .pred %p<4>;"]
    for i in range(len(shapes)):
        lines.append(f"ld.param.u64 %d{i},[a{i}];")
    lines += ["ld.param.u64 %d3,[output];", "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
              "mad.lo.u32 %r2,%r1,128,%r0;", f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;"]
    grid, threads = ((count+127)//128, 1, 1), 128

    def load(base, index, dest):
        lines.extend([f"mul.wide.u32 %d8,{index},4; add.u64 %d9,%d{base},%d8;",
                      f"ld.global.f32 %f{dest},[%d9];"])

    if op == "transpose2d":
        # out[r][c] = in[c][r] over a flat 1-D grid (no grid-y row limit).
        rows, cols = out
        lines += [f"div.u32 %r3,%r2,{cols}; rem.u32 %r4,%r2,{cols}; mad.lo.u32 %r7,%r4,{rows},%r3;"]
        load(0, "%r7", 0)
    elif op in ("copy", "detach") and in_dtype == "i64":
        lines += ["mul.wide.u32 %d8,%r2,8; add.u64 %d9,%d0,%d8; ld.global.u64 %d10,[%d9];",
                  "add.u64 %d9,%d3,%d8; st.global.u64 [%d9],%d10;", "done:", "ret;", "}"]
        return KernelSpec(name, op, shapes, out, attrs, grid, threads, "\n".join(lines)+"\n")
    elif op in ("copy", "detach") and in_dtype == "bool":
        lines += ["cvt.u64.u32 %d8,%r2; add.u64 %d9,%d0,%d8; ld.global.u8 %r3,[%d9];",
                  "add.u64 %d9,%d3,%d8; st.global.u8 [%d9],%r3;", "done:", "ret;", "}"]
        return KernelSpec(name, op, shapes, out, attrs, grid, threads, "\n".join(lines)+"\n")
    else:
        for i in range(min(len(shapes), 2)):
            load(i, "%r2", i)
    if op == "fill":
        value = attrs.get("value", 1.0)
        lines += [f"mov.f32 %f0,{_INFINITE_FILLS[value] if value in _INFINITE_FILLS else _float(value)};"]
    elif op == "relu":
        lines += ["max.f32 %f0,%f0,0f00000000;"]
    elif op == "relu_backward":
        lines += ["setp.gt.f32 %p1,%f1,0f00000000; selp.f32 %f0,%f0,0f00000000,%p1;"]
    elif op in ("add", "mul"):
        if len(shapes) == 1:
            lines += [f"mov.f32 %f1,{_float(attrs['scalar'])};"]
        lines += [f"{op}.rn.f32 %f0,%f0,%f1;"]
    elif op == "sgd":
        lines += ["ld.param.f32 %f2,[rate]; mul.rn.f32 %f1,%f1,%f2; sub.rn.f32 %f0,%f0,%f1;"]
    elif op == "mse_grad":
        lines += [f"sub.rn.f32 %f0,%f0,%f1; mul.rn.f32 %f0,%f0,{_float(2/count)};"]
        if len(shapes) == 3:
            lines += ["ld.global.f32 %f1,[%d2]; mul.rn.f32 %f0,%f0,%f1;"]
    lines += ["mul.wide.u32 %d8,%r2,4; add.u64 %d9,%d3,%d8;", "st.global.f32 [%d9],%f0;",
              "done:", "ret;", "}"]
    return KernelSpec(name, op, shapes, out, attrs, grid, threads, "\n".join(lines)+"\n")


def tensor_specs(plan):
    specs = {}
    for spec in list(plan.get("inputs", [])) + list(plan.get("parameters", [])):
        if spec["name"] in specs:
            raise ValueError("duplicate tensor name")
        specs[spec["name"]] = spec
    for name, spec in plan.get("buffers", {}).items():
        if name in specs:
            if specs[name].get("dtype", "f32") != spec.get("dtype", "f32") or shape_of(specs[name], dtypes=("f32","i64","bool")) != shape_of(spec, dtypes=("f32","i64","bool")):
                raise ValueError("buffer metadata disagrees with input/parameter")
            continue
        specs[name] = spec
    for spec in specs.values():
        shape_of(spec, dtypes=("f32","i64","bool"))
    for spec in plan.get("parameters", []):
        if "complex_shape" in spec:
            dims = shape_of({"shape": spec["complex_shape"], "dtype": "f32"})
            if (spec.get("dtype") != "f32" or spec["shape"] != [math.prod(dims), 2]
                    or spec.get("requires_grad") is not False):
                raise ValueError("complex model state must have packed FP32 storage without parameter gradients")
    return specs


def _tensor_options(plan):
    mode = plan.get("math", "fp32")
    packing = plan.get('tensor_packing','separate')
    if packing not in ('separate','dual') or packing=='dual' and mode!=FP16_MATH:
        raise ValueError('dual tensor packing requires explicit f16_rne_f32_accum math')
    if mode not in MODEL_MATH_MODES:
        raise ValueError(f"unsupported native model numerical policy: {mode}")
    attrs = {"math_mode": mode, "packing": packing}
    if "bf16_kernel_policy" in plan:
        if mode != BF16_MATH or plan["bf16_kernel_policy"] != "tiled":
            raise ValueError("BF16 kernel policy 'tiled' requires BF16 model math")
        attrs["bf16_kernel_policy"] = "tiled"
    return attrs


def tensor_recipes(plan, specs=None):
    options = _tensor_options(plan)
    if options["math_mode"] == "fp32":
        return {}
    from .kernels_tensor import emit_tensor_recipe
    specs = specs or tensor_specs(plan)
    from . import tensor_projection
    composed = tensor_projection.match(plan)
    recipes = {}
    for step in ([] if composed else plan.get("steps", [])) + plan.get("backward", {}).get("steps", []):
        if step["kernel"] in ("linear", "linear_dx", "linear_dw", "bmm", "bmm_dx", "bmm_dw"):
            recipe = emit_tensor_recipe(step["kernel"], [specs[x] for x in step["inputs"]],
                                        specs[step["output"]], options)
            if recipe is not None:
                recipes[recipe.name] = recipe
    if composed:
        recipe = tensor_projection.recipe()
        recipes[recipe.name] = recipe
    return recipes


def prepare(plan):
    """Return validated executable steps and unique kernel contracts, including training helpers."""
    if plan.get("schema") != 1 or plan.get("arch","sm_80") != "sm_80":
        raise ValueError("unsupported native model plan schema")
    from .kernels_decode_attention import DECODE_OPS
    inference_only = plan.get("inference_only", False)
    if type(inference_only) is not bool or inference_only and (plan.get("backward") or plan.get("training")):
        raise ValueError("invalid inference-only model plan")
    if not inference_only and any(step.get("kernel") in DECODE_OPS for step in plan.get("steps", [])):
        raise ValueError("fused decode attention requires an inference-only plan")
    if plan.get("math", "fp32") != "fp32" and any(step.get("kernel") == "bmm_tiny" for step in plan.get("steps", [])):
        raise ValueError("tiny BMM requires FP32 matrix math")
    specs = tensor_specs(plan)
    from .optimization import validate_aliases, validate_storage
    expected_domains=[]
    external_inputs={s['name'] for s in plan.get('inputs',[])}
    for step in plan.get('steps',[]):
        op = step.get('kernel')
        if op in ('embedding','embedding_bag','gather','linear_gather','index_select','index_sum','index_sum_sorted','scatter_add','one_hot'):
            lower = 0
            if op in ('gather', 'index_select', 'index_sum', 'index_sum_sorted', 'scatter_add'):
                from .kernels_indexing import gather_axis, index_select_axis
                source, index = step['inputs'][:2]
                if op in ('index_sum', 'index_sum_sorted', 'scatter_add'):
                    source = step['output']
                axis_for = gather_axis if op in ('gather', 'scatter_add') else index_select_axis
                axis = axis_for(specs[source]['shape'], specs[index]['shape'], step['attrs'].get('dim'))
                upper = specs[source]['shape'][axis]
                if op == 'index_select' and step['attrs'].get('wrap_negative') is True:
                    lower = -upper
            elif op == 'one_hot':
                index = step['inputs'][0]
                upper = specs[step['output']]['shape'][-1]
            elif op == 'linear_gather':
                if plan.get('math', 'fp32') not in ('fp32', TF32X3_MATH):
                    raise ValueError('selected linear requires FP32 model math')
                index = step['inputs'][-1]
                upper = specs[step['inputs'][1]]['shape'][0]
                if step['attrs'].get('wrap_negative') is True:
                    lower = -upper
            else:
                index = step['inputs'][0]
                upper = specs[step['inputs'][-1]]['shape'][0]
            if op == 'embedding_bag':
                if index not in external_inputs:
                    raise ValueError('embedding indices must be external validated inputs')
            elif specs[index].get('dtype') != 'i64':
                raise ValueError(f'{op} indices must have i64 dtype')
            if index in external_inputs:
                domain={'name':index,'lower':lower,'upper':upper}
                if domain not in expected_domains:expected_domains.append(domain)
            elif index.startswith('constant:') and index in plan.get('constants', {}):
                import base64
                raw = base64.b64decode(plan['constants'][index])
                count = math.prod(specs[index]['shape'])
                if len(raw) != 8 * count:
                    raise ValueError(f'constant {op} index byte count mismatch')
                if any(v < lower or v >= upper for (v,) in struct.iter_unpack('<q', raw)):
                    raise ValueError(f'{index}: {op} index outside [{lower}, {upper})')
    if plan.get('index_domains',[])!=expected_domains:raise ValueError('index domains differ from executable graph')
    from .kernels_ragged import ragged_domains
    if plan.get('ragged_domains', []) != ragged_domains(plan, specs):
        raise ValueError('EmbeddingBag offset domains differ from executable graph')
    if type(plan.get('optimizer_fusion',False)) is not bool:raise ValueError('optimizer_fusion must be boolean')
    aliases = validate_aliases(plan)
    validate_storage(plan)
    recipes = tensor_recipes(plan, specs)
    tensor_options = _tensor_options(plan) if recipes else None
    available = {s["name"] for s in plan.get("inputs", []) + plan.get("parameters", [])}
    steps = []
    kernels = {}
    state_updates = plan.get("state_updates", {})
    if not isinstance(state_updates, dict):
        raise ValueError("native state updates must map owned buffers to forward values")
    owned = {spec["name"] for spec in plan.get("parameters", [])
             if spec.get("requires_grad") is False and spec["name"].startswith("parameter:")}
    external = available.copy()
    for phase, raw_steps in (("forward", plan.get("steps", [])),
                             ("backward", plan.get("backward", {}).get("steps", []))):
        if phase == "backward":
            available.update(plan.get("backward", {}).get("seed_grads", {}).values())
        for step in raw_steps:
            names = step.get("inputs", [])
            output = step.get("output")
            if output not in specs or any(x not in available for x in names):
                raise ValueError("native plan has undefined tensor use/output")
            if output in names or output in available:
                raise ValueError("native graph steps require unique, non-aliasing output buffers")
            if output in aliases:
                steps.append({**step, 'phase': phase, 'alias': True})
                available.add(output)
                continue
            if step["kernel"] == "custom":
                from .custom_runtime import validate_custom_step
                validate_custom_step(plan, step, specs)
                entry = {**step, "phase": phase, "entry": step["attrs"]["entry"], "custom": True}
                if step["attrs"].get("zero_outputs"):
                    zero = emit_kernel("fill", [], specs[output], {"value": 0.0})
                    kernels[zero.name] = zero
                    entry["zero_entry"] = zero.name
                steps.append(entry)
                available.add(output)
                continue
            kernel = emit_kernel(step["kernel"], [specs[x] for x in names], specs[output], step.get("attrs"))
            recipe = None
            if recipes and step["kernel"] in ("linear", "linear_dx", "linear_dw", "bmm", "bmm_dx", "bmm_dw"):
                from .kernels_tensor import emit_tensor_recipe
                recipe = emit_tensor_recipe(step["kernel"], [specs[x] for x in names], specs[output],
                                            tensor_options)
            if recipe is not None:
                steps.append({**step, "phase": phase, "entry":recipe.name, "tensor":True})
            else:
                kernels[kernel.name] = kernel
                steps.append({**step, "phase": phase, "entry": kernel.name})
            available.add(output)
        if phase == "forward":
            if any(x not in available for x in plan.get("outputs", [])):
                raise ValueError("native plan output is not defined")
            if any(name not in owned or not isinstance(value, str) or value not in available - external
                   for name, value in state_updates.items()):
                raise ValueError("native state updates need owned buffers and distinct forward values")
    if state_updates:
        from .kernels_semantics import STATUS_OPS
        checked = plan.get("loss") == "cross_entropy" or any(k.op in STATUS_OPS for k in kernels.values())
        op = "state_commit_checked" if checked else "copy"
        for name, value in sorted(state_updates.items()):
            kinds = ("f32", "i64")
            if shape_of(specs[name], dtypes=kinds) != shape_of(specs[value], dtypes=kinds):
                raise ValueError("native state updates must preserve tensor shape")
            kernel = emit_kernel(op, [specs[value]], specs[name])
            kernels[kernel.name] = kernel
            steps.append({"kernel": op, "phase": "state", "entry": kernel.name, "inputs": [value], "output": name})
    backward = plan.get("backward", {})
    for output, seed in backward.get("seed_grads", {}).items():
        if output not in plan.get("outputs", []) or seed not in specs or shape_of(specs[output]) != shape_of(specs[seed]):
            raise ValueError("invalid backward seed contract")
        for value in (0.0, 1.0):
            kernel = emit_kernel("fill", [], specs[seed], {"value": value})
            kernels[kernel.name] = kernel
    for category in ("grad_inputs", "grad_parameters"):
        for original, gradient in backward.get(category, {}).items():
            if original not in specs or gradient not in available or shape_of(specs[original]) != shape_of(specs[gradient]):
                raise ValueError("invalid backward gradient contract")
    from .kernels_mse import mse_partial_spec, parallel_mse_output
    mse_partials_for = plan.get("mse_partials_for")
    if "mse_partials_for" in plan and (not isinstance(mse_partials_for, str)
                                      or mse_partials_for != parallel_mse_output(plan, specs)):
        raise ValueError("invalid partitioned MSE output in model plan")
    for output in plan.get("outputs", []):
        if specs[output].get("dtype", "f32") != "f32":
            continue
        prediction = specs[output]
        loss = {"shape": []}
        if output == mse_partials_for:
            count = math.prod(prediction["shape"])
            partials = mse_partial_spec(count)
            loss_kernels = (emit_kernel("mse_partials", [prediction] * 2, partials),
                            emit_kernel("mse_finish", [partials], loss, {"count": count}))
        else:
            loss_kernels = (emit_kernel("mse", [prediction] * 2, loss),)
        for kernel in (*loss_kernels, emit_kernel("mse_grad", [prediction] * 2, prediction)):
            kernels[kernel.name] = kernel
    for name in backward.get("grad_parameters", {}):
        kernel = emit_kernel("sgd", [specs[name]]*2, specs[name])
        kernels[kernel.name] = kernel
    from .optimization import shortlist_sgd_expansions
    from .kernels_selected_backward import emit_shortlist_sgd
    for name, expansion in shortlist_sgd_expansions(plan).items():
        kernel = emit_shortlist_sgd(expansion["kernel"], [specs[x] for x in expansion["inputs"]],
                                    specs[expansion["output"]], specs[name])
        kernels[kernel.name] = kernel
    clip_norm = plan.get("clip_grad_norm")
    if clip_norm is not None:
        if (isinstance(clip_norm, bool) or type(clip_norm) not in (int, float)
                or not math.isfinite(clip_norm) or float(clip_norm) <= 0.0):
            raise ValueError("clip_grad_norm must be finite and positive")
        grad_params = list(backward.get("grad_parameters", {}))
        if grad_params:
            scalar = {"shape": []}
            for name in grad_params:
                for k_spec in (
                    emit_kernel("grad_norm_sq", [specs[name]], scalar),
                    emit_kernel("clip_grad_scale", [specs[name], scalar], specs[name]),
                ):
                    kernels[k_spec.name] = k_spec
            k_coef = emit_kernel("clip_grad_coef", [{"shape": [len(grad_params)]}], scalar, {"max_norm": float(clip_norm)})
            kernels[k_coef.name] = k_coef
    from .optimizer import optimizer_options
    options = optimizer_options(plan.get("optimizer", {}))
    if options["name"] == "sgd" and options != {"name":"sgd"}:
        for name in backward.get("grad_parameters", {}):
            for op in (("sgd_buffer_init","sgd_buffer","sgd_update") if options.get("momentum",0) else ("sgd_update",)):
                arity=2 if op=="sgd_buffer_init" or op=="sgd_update" and not options.get("momentum",0) else 3
                kernel=emit_kernel(op,[specs[name]]*arity,specs[name],options)
                kernels[kernel.name]=kernel
    elif options["name"] != "sgd":
        if options.get("amsgrad",False) and plan.get("optimizer_fusion",False):
            raise ValueError("AMSGrad requires split optimizer updates")
        for name in backward.get("grad_parameters", {}):
            for op in (("adam_m", "adam_v", "adam_update", "adam_max") if options.get("amsgrad",False) else
                       ("adam_m", "adam_v", "adam_update", "adam_fused")):
                arity=2 if op=="adam_max" else 4 if op in ("adam_update","adam_fused") else 3
                kernel = emit_kernel(op, [specs[name]]*arity, specs[name], options)
                kernels[kernel.name] = kernel
    loss_out = plan.get("loss_output")
    if loss_out is not None:
        if loss_out not in plan.get("outputs", []):
            raise ValueError("loss_output must name a captured model output")
    elif len(plan.get("outputs", [])) == 1:
        loss_out = plan["outputs"][0]
    if plan.get("loss", "mse") == "cross_entropy":
        if loss_out is None:
            raise ValueError("cross_entropy training requires one logits output")
        output = specs[loss_out]
        dims = shape_of(output)
        if len(dims) < 2:
            raise ValueError("cross_entropy expects rank-two or higher [..., classes] logits")
        ign = plan.get("ignore_index")
        if ign is not None and type(ign) is not int:
            raise ValueError("cross_entropy ignore_index must be an integer or None")
        ls = float(plan.get("label_smoothing", 0.0))
        if not 0.0 <= ls <= 1.0 or not math.isfinite(ls):
            raise ValueError("cross_entropy label_smoothing must be in [0, 1]")
        ce_attrs = {}
        if ign is not None:
            ce_attrs["ignore_index"] = ign
        if ls != 0.0:
            ce_attrs["label_smoothing"] = ls
        labels = {"shape": list(dims[:-1]), "dtype": "i64"}
        row_spec = {"shape": list(dims[:-1])}
        kernel = emit_kernel("ce_rows", [output, labels], row_spec, ce_attrs)
        kernels[kernel.name] = kernel
        if ign is not None:
            inv_spec = {"shape": [], "dtype": "f32"}
            for k_spec in (
                emit_kernel("inv_valid", [labels], inv_spec, {"ignore_index": ign}),
                emit_kernel("ce_mean", [row_spec, inv_spec], {"shape": []}),
                emit_kernel("ce_grad", [output, labels, inv_spec], output, ce_attrs),
            ):
                kernels[k_spec.name] = k_spec
        else:
            kernel = emit_kernel("mean", [row_spec], {"shape": []})
            kernels[kernel.name] = kernel
            kernel = emit_kernel("ce_grad", [output, labels], output, ce_attrs)
            kernels[kernel.name] = kernel
    elif plan.get("loss", "mse") != "mse":
        raise ValueError("unsupported native loss policy")
    from . import tensor_projection
    composed = tensor_projection.match(plan)
    if composed:
        recipe = tensor_projection.recipe()
        names, output = composed
        steps = [{'kernel': 'projection_sum3', 'entry': recipe.name, 'inputs': names,
                  'output': output, 'phase': 'forward', 'tensor': True},
                 *[step for step in steps if step['phase'] != 'forward']]
    return specs, steps, kernels


def _build_bundle_uncached(plan, weights=None, output_dir=None, *, opt_level="opt", sass_listings=True):
    """Compile all graph kernels with OA; ptxas is only the donor/reference tool.

    Accept ``build_bundle(plan, directory)`` or the frontend's three-argument
    spelling. Weight serialization belongs to the calling project worker.
    """
    if output_dir is None:
        output_dir, weights = weights, None
    root = Path(output_dir).resolve()
    from openassembler import build
    from openassembler.container.elf import Elf
    specs, steps, kernels = prepare(plan)
    if not kernels:
        raise ValueError("native model plan contains no executable kernels")
    source = root / "sources" / "native.ptx"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(".version 8.7\n.target sm_80\n.address_size 64\n" + "\n".join(kernels[name].ptx for name in sorted(kernels)))
    if type(sass_listings) is not bool:
        raise ValueError('sass_listings must be a boolean')
    result = build.compile_paths(source, root / "native", build.Options(
        arch="sm_80", opt_level=opt_level, fallback=None, no_sass=not sass_listings))
    if result.rc:
        failure = next(iter(result.errors), {})
        kernel = next(iter(failure.get("kernels", ())), {})
        detail = failure.get("error") or kernel.get("error")
        message = "OA native model kernel compilation failed"
        raise RuntimeError(f"{message}. {build._brief(detail)}" if detail else message)
    manifest = json.loads((root / "native" / "manifest.json").read_text())
    entries = manifest.get("sources", [])
    if not entries:
        entries = manifest.get("entries", [])
    if len(entries) != 1 or entries[0].get("failed"):
        raise RuntimeError("native model build is incomplete")
    entry = entries[0]
    if {k["name"] for k in entry["kernels"]} != set(kernels) or any(k.get("compiled_by") != "openassembler" for k in entry["kernels"]):
        raise RuntimeError("native model build contains unknown or non-OA kernels")
    cubin_path = root / "native" / entry["cubin"]
    raw = cubin_path.read_bytes(); elf = Elf.parse(raw)
    if elf.cuda_sm != 80:
        raise RuntimeError("native model requires SM80 CUDA cubin")
    sections = {s.name[6:]: s for s in elf.sections if s.name.startswith(".text.") and s.data}
    if set(sections) != set(kernels):
        raise RuntimeError("native cubin contains unknown executable functions")
    records = {}
    for name, kernel in kernels.items():
        records[name] = {"compiled_by": "openassembler", "signature": kernel.signature,
                         "launch": kernel.launch, "text_sha256": hashlib.sha256(sections[name].data).hexdigest(),
                         "registers": next(x["registers"] for x in entry["kernels"] if x["name"] == name)}
    ledger = {"schema": 1, "backend": "openassembler-native", "arch": "sm_80",
              "plan_sha256": hashlib.sha256(canonical(plan)).hexdigest(),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "cubin": cubin_path.relative_to(root).as_posix(), "cubin_sha256": hashlib.sha256(raw).hexdigest(),
              "kernels": records, "steps": steps,
              "numerical_contract": "FP32 storage; FP32 FMA matrix accumulation in K order; deterministic parallel reductions; finite bounded inputs; no tensor-core substitution"}
    if plan.get("custom_kernels"):
        from .custom_runtime import build_custom_kernels
        ledger["custom_kernels"] = build_custom_kernels(root, plan, sass_listings=sass_listings)
    recipes = tensor_recipes(plan,specs)
    if recipes:
        from .kernels_tensor import build_tensor_kernels
        ledger["tensor_kernels"] = build_tensor_kernels(root,recipes.values(),sass_listings=sass_listings)
        ledger["tensor_recipes"] = {name:recipe_record(recipe) for name,recipe in recipes.items()}
        ledger["numerical_contract"] = "FP16 RNE operands and FP32 tensor accumulation/output; straight-through cast derivative; deterministic parallel FP32 reductions"
        if plan.get("math") == BF16_MATH:
            ledger["numerical_contract"] = "BF16 RNE matrix operands with FP32 accumulation/output; straight-through cast derivative; deterministic parallel FP32 reductions"
        elif plan.get("math") == TF32X3_MATH:
            ledger["numerical_contract"] = "FP32 storage and gradients. Eligible forward projections sum three TF32 part products with FP32 accumulation."
    (root / "plan.json").write_bytes(canonical(plan))
    (root / "native-ledger.json").write_bytes(canonical(ledger))
    if weights is not None:
        from .runtime import save_weights
        save_weights(weights, plan, root)
    return ledger


def build_bundle(plan, weights=None, output_dir=None, *, opt_level="opt", sass_listings=True,
                 cache=True, cache_dir=None):
    """Build an OA model bundle, reusing only validated OA executable artifacts.

    ``cache=False`` forces a clean compilation for experiments and compiler
    diagnostics. The default persistent cache excludes weights and all donor
    reference cubins; every hit is validated against the current compiler and
    plan before reuse.
    """
    if output_dir is None:
        output_dir,weights=weights,None
    if type(cache) is not bool:raise TypeError('cache must be a boolean')
    if not cache:return _build_bundle_uncached(plan,weights,output_dir,opt_level=opt_level,sass_listings=sass_listings)
    from .model_cache import cached_build_bundle
    result=cached_build_bundle(plan,weights,output_dir,cache_dir=cache_dir,opt_level=opt_level,
                               sass_listings=sass_listings,build=_build_bundle_uncached)
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    (root/'model-cache-result.json').write_bytes(canonical({k:v for k,v in result.items() if k!='native_ledger'}))
    return result['native_ledger']


def recipe_record(recipe):
    return {"signature":recipe.signature,"workspaces":recipe.workspaces,
            "stages":[{"entry":s.name,"inputs":list(s.inputs),"output":s.output} for s in recipe.stages]}
