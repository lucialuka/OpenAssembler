"""CPU-only mathematical controls for native graph numeric contracts.

This interpreter cannot accept CUDA tensors and is never a deployment fallback.
FP32 capture is additionally checked against the original Module/autograd. The
explicit FP16 and BF16 modes prescribe independent operand RNE casts for every forward,
input-gradient and weight-gradient matrix product, with FP32 master state.
"""
from __future__ import annotations

import math

from .graph import ModelGraphError, _torch
from .kernels_pointwise import POINTWISE_OPS, reference as pointwise_reference
from .kernels_pool import POOL_OPS, reference as pool_reference
from .model_rng import NORMAL_OP
from .precision import MATRIX_OPERANDS, MODEL_MATH_MODES


def _decode_constants(plan, torch):
    import base64
    dtype_map = {"f32": torch.float32, "i64": torch.int64, "bool": torch.bool}
    out = {}
    for target, encoded in plan.get("constants", {}).items():
        spec = plan["buffers"][target]
        dtype = dtype_map[spec.get("dtype", "f32")]
        raw = base64.b64decode(encoded)
        out[target] = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(spec["shape"]).clone()
    return out


def _philox_words(count, seed, op_salt, rng_step, torch):
    n_quads = (count + 3) // 4
    q = torch.arange(n_quads, dtype=torch.int64)
    c0 = q & 0xFFFFFFFF
    c1 = torch.zeros_like(q)
    c2 = torch.full_like(q, rng_step & 0xFFFFFFFF)
    c3 = torch.full_like(q, (rng_step >> 32) & 0xFFFFFFFF)
    k0 = seed & 0xFFFFFFFF
    k1 = ((seed >> 32) ^ op_salt) & 0xFFFFFFFF
    for rnd in range(10):
        p0 = c0 * 0xD2511F53
        lo0 = p0 & 0xFFFFFFFF
        hi0 = (p0 >> 32) & 0xFFFFFFFF
        p1 = c2 * 0xCD9E8D57
        lo1 = p1 & 0xFFFFFFFF
        hi1 = (p1 >> 32) & 0xFFFFFFFF
        c0 = (hi1 ^ c1 ^ k0) & 0xFFFFFFFF
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & 0xFFFFFFFF
        c3 = lo0
        if rnd < 9:
            k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
            k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return torch.stack((c0, c1, c2, c3), dim=1)


def _philox_dropout_mask(count, p, seed, op_salt, rng_step, torch):
    u32 = _philox_words(count, seed, op_salt, rng_step, torch).reshape(-1)[:count]
    u = u32.to(torch.float32) * float.fromhex("0x1.0p-32")
    return u >= float(p)


def _philox_normal(shape, attrs, rng_step, torch):
    count = math.prod(shape)
    words = _philox_words(count, attrs["seed"], attrs["op_salt"], rng_step, torch)
    uniforms = ((words >> 9).double() + 0.5) * 2**-23
    radius = (-2 * uniforms[:, ::2].log()).sqrt()
    angle = math.tau * uniforms[:, 1::2]
    values = torch.stack((radius * angle.cos(), radius * angle.sin()), dim=-1)
    return values.flatten()[:count].float().reshape(shape)


def _decode_attention(torch, operands, attrs, partial):
    query, key, value, *mask = operands
    rows, depth = query.shape[-2:]
    keys, values = value.shape[-2:]
    q = query.reshape(-1, rows, depth)
    k = key.reshape(-1, keys, depth).repeat_interleave(attrs["repeat"], dim=0)
    v = value.reshape(-1, keys, values).repeat_interleave(attrs["repeat"], dim=0)
    scores = (q @ k.transpose(-1, -2)) * attrs["scale"]
    if mask:
        scored = scores.reshape(*query.shape[:-1], keys)
        scores = (scored.masked_fill(~mask[0], float("-inf")) if mask[0].dtype == torch.bool
                  else scored + mask[0]).reshape_as(scores)
    elif attrs["causal"]:
        scores = scores.masked_fill(torch.arange(keys) > torch.arange(rows)[:, None], float("-inf"))
    if not partial:
        return torch.softmax(scores, -1).nan_to_num(nan=0.0) @ v
    from .kernels_decode_attention import TILE_KEYS, decode_tile_count

    tiles = decode_tile_count(rows, keys, attrs["causal"])
    padded = tiles * TILE_KEYS
    scores = torch.nn.functional.pad(scores[..., :padded], (0, max(0, padded - keys)), value=float("-inf"))
    v = torch.nn.functional.pad(v[:, :padded], (0, 0, 0, max(0, padded - keys)))
    score_tiles = scores.reshape(-1, rows, tiles, TILE_KEYS)
    maximum = score_tiles.amax(dim=-1, keepdim=True)
    weights = (score_tiles - maximum).exp().nan_to_num(nan=0.0)
    denom = weights.sum(dim=-1, keepdim=True)
    numerator = (weights.transpose(1, 2) @ v.reshape(-1, tiles, TILE_KEYS, values)).transpose(1, 2)
    return torch.cat((maximum, denom, numerator), dim=-1).reshape(-1, tiles, values + 2)


class CPUReference:
    def __init__(self, plan, weights):
        self.torch = _torch()
        self.plan = plan
        self.weights = {spec["name"]: self._check(weights[spec["name"]], spec).detach().clone()
                        for spec in plan["parameters"]}
        self.constants = _decode_constants(plan, self.torch)
        mode = plan.get("math", "fp32")
        if mode not in MODEL_MATH_MODES:
            raise ModelGraphError("unsupported CPU reference numerical contract")
        dtype = MATRIX_OPERANDS.get(mode)
        self._matrix_dtype = {"f16": self.torch.float16, "bf16": self.torch.bfloat16}.get(dtype)
        self.state = None
        self._optimizer = None
        self._rng_step = 0
        self._forward_rng_step = 0

    def _check(self, value, spec, allow_ragged_1d=False):
        expected_dtype = {"f32":self.torch.float32,"i64":self.torch.int64,"bool":self.torch.bool}[spec.get("dtype","f32")]
        shape_ok = (value.ndim == 1) if allow_ragged_1d else (list(value.shape) == spec["shape"])
        if not isinstance(value, self.torch.Tensor) or value.device.type != "cpu" or value.dtype != expected_dtype or not shape_ok:
            raise ModelGraphError(f"mathematical reference requires shape-matched CPU tensors of declared dtype {spec.get('dtype', 'f32')}")
        return value

    def _matrix(self, a, b):
        if self._matrix_dtype is not None:
            a, b = a.to(self._matrix_dtype).float(), b.to(self._matrix_dtype).float()
            if not bool(self.torch.isfinite(a).all()) or not bool(self.torch.isfinite(b).all()):
                precision = "FP16" if self._matrix_dtype == self.torch.float16 else "BF16"
                raise ModelGraphError(f"matrix operand overflows explicit {precision} finite-input contract")
        return a @ b

    def _steps(self, steps):
        torch = self.torch
        for step in steps:
            op, names, out = step["kernel"], step["inputs"], step["output"]
            xs, attrs = [self.state[x] for x in names], step.get("attrs", {})
            dims = self.plan["buffers"][out]["shape"]
            if op == "linear":
                result = self._matrix(xs[0], xs[1].t())
                if len(xs) == 3:
                    result = result + xs[2]
            elif op == "linear_gather":
                bias = xs[2] if len(xs) == 4 else None
                dense = torch.nn.functional.linear(xs[0], xs[1], bias)
                rows = math.prod(dims[:-1])
                dense = dense[:rows].reshape(*dims[:-1], dense.shape[-1])
                index = xs[-1]
                if index.ndim == 1:
                    if attrs.get("wrap_negative"):
                        index = torch.where(index < 0, index + dense.shape[-1], index)
                    result = dense.index_select(-1, index)
                else:
                    result = dense.gather(-1, index)
            elif op == "nonfinite_tiles":
                from .kernels_selected_backward import NONFINITE_TILE_ELEMENTS

                result = torch.stack([(~tile.isfinite()).any()
                                      for tile in xs[0].flatten().split(NONFINITE_TILE_ELEMENTS)])
            elif op == "nonfinite_columns":
                result = (~xs[0].isfinite()).any(0)
            elif op in ("argmax", "argmin"):
                result = getattr(torch, op)(xs[0], **attrs)
            elif op in ("argmax_partials", "argmin_partials"):
                from .kernels_arg_extreme import ARG_TILE, arg_geometry

                _, width, _, _ = arg_geometry(xs[0].shape, attrs["dim"], attrs["keepdim"])
                rows = xs[0].reshape(-1, width)
                maximum = op == "argmax_partials"
                padded = torch.nn.functional.pad(rows, (0, (-width) % ARG_TILE),
                                                 value=float("-inf" if maximum else "inf"))
                tiles = padded.reshape(*dims, ARG_TILE)
                local_index = (tiles.argmax if maximum else tiles.argmin)(-1, keepdim=True)
                values = tiles.gather(-1, local_index).squeeze(-1).contiguous()
                bits = values.view(torch.int32).to(torch.int64) & 0xffffffff
                bits = torch.where(values == 0, 0, bits)
                ordered = torch.where(bits < 0x80000000, bits ^ 0x80000000, bits ^ 0xffffffff)
                if not maximum:
                    ordered ^= 0xffffffff
                ordered = torch.where(values.isnan(), 0xffffffff, ordered)
                index = local_index.squeeze(-1) + ARG_TILE * torch.arange(dims[-1])
                result = (ordered << 32) | (index ^ 0xffffffff)
            elif op == "arg_extreme_finish":
                # Flip the sign bit so the signed tensor max compares unsigned keys.
                winner = (xs[0] ^ -(1 << 63)).amax(-1)
                result = ((winner & 0xffffffff) ^ 0xffffffff).reshape(dims)
            elif op in ("linear_dw_expand", "bias_grad_expand"):
                selected, mask, *flags = xs
                positions = torch.arange(selected.shape[0])
                header = int(selected.shape[0] > 32)
                bits = (mask.index_select(1, positions // 32 + header) >> (positions % 32)) & 1
                matched = bits.any(1)
                result = selected.new_zeros(dims)
                if flags:
                    result[:, flags[0]] = float("nan")
                result[matched] = selected[bits[matched].argmax(1)]
            elif op == "shortlist_order":
                width = attrs["width"]
                positions = torch.arange(dims[0])
                index = torch.where(xs[0] < 0, xs[0] + width, xs[0]) if attrs["wrap_negative"] else xs[0]
                index = torch.where((index >= 0) & (index < width), index, width)
                ordered = index.argsort(stable=True)
                result = (index[ordered] << 32) | positions[ordered]
            elif op in ("shortlist_matrix_seeds", "shortlist_matrix_weights"):
                source, order = xs
                classes = order >> 32
                picks = order & 0xffffffff
                unique = torch.ones_like(order, dtype=torch.bool)
                unique[1:] = classes[1:] != classes[:-1]
                seeds = op == "shortlist_matrix_seeds"
                width = attrs["width"] if seeds else source.shape[0]
                valid = unique & (classes < width) & (picks < order.numel())
                slots = torch.where(valid)[0]
                if seeds:
                    result = source.new_full(dims, -0.0)
                    result[:, slots] = source[:, picks[slots]]
                else:
                    result = source.new_zeros(dims)
                    result[slots] = source[classes[slots]]
            elif op == "linear_dx_compact":
                compact, weight, order, _, _ = xs
                classes = order >> 32
                picks = order & 0xffffffff
                valid = (classes < weight.shape[0]) & (picks < compact.shape[-1])
                dense = compact.new_zeros((compact.shape[0], weight.shape[0]))
                dense[:, classes[valid]] = compact[:, picks[valid]]
                result = self._matrix(dense, weight)
            elif op == "linear_dx_checked":
                compact, weight, _, mask, _ = xs
                positions = torch.arange(compact.shape[1])
                header = int(compact.shape[1] > 32)
                hits = (mask.index_select(1, positions // 32 + header) >> (positions % 32)) & 1
                present = hits.any(1)
                dense = compact.new_zeros((compact.shape[0], weight.shape[0]))
                dense[:, present] = compact[:, hits[present].argmax(1)]
                result = self._matrix(dense, weight)
            elif op == "nonzero_rows":
                rows, width = xs[0].shape
                groups = dims[0]
                nonzero = torch.nn.functional.pad(xs[0] != 0, (0, 0, 0, groups * 32 - rows))
                bits = (1 << torch.arange(32, dtype=torch.int64)).view(1, 32, 1)
                result = (nonzero.reshape(groups, 32, width) * bits).sum(1)
            elif op in ("linear_dx", "linear_dx_selected"):
                result = self._matrix(xs[0], xs[1])
            elif op in ("linear_dw", "linear_dw_selected"):
                result = self._matrix(xs[0].t(), xs[1])
            elif op == "bmm":
                result = self._matrix(xs[0], xs[1])
            elif op == "matrix_inverse":
                result = torch.linalg.inv(xs[0]).contiguous()
            elif op == "jacobi_svd":
                u, singular, vh = torch.linalg.svd(torch.complex(xs[0], xs[1]), full_matrices=False)
                batches = dims[0]
                result = torch.cat([value.reshape(batches, -1)
                                    for value in (u.real, u.imag, singular, vh.real, vh.imag)], dim=1)
            elif op == "diagonal_embed":
                result = torch.diag_embed(xs[0], **attrs)
            elif op == "diagonal_extract":
                result = xs[0].diagonal(**attrs).contiguous()
            elif op == "bmm_tiny":
                result = self._matrix(xs[0], xs[1].transpose(-1, -2))
            elif op in ("attention_scores", "attention_values"):
                right = xs[1].reshape(-1, *xs[1].shape[-2:]).repeat_interleave(attrs["repeat"], dim=0)
                if op == "attention_scores":
                    result = self._matrix(xs[0], right.transpose(-1, -2)) * attrs["scale"]
                    if attrs["causal"]:
                        result = result.tril()
                else:
                    result = self._matrix(xs[0], right)
            elif op in ("decode_attention", "decode_attention_partials"):
                result = _decode_attention(torch, xs, attrs, op == "decode_attention_partials")
            elif op == "decode_attention_merge":
                maximum, denom, numerator = xs[0].split((1, 1, xs[0].shape[-1] - 2), dim=-1)
                scale = (maximum - maximum.amax(dim=1, keepdim=True)).exp().nan_to_num(nan=0.0)
                length = (denom * scale).sum(dim=1)
                combined = (numerator * scale).sum(dim=1)
                result = torch.where(length > 0, combined / length, 0).reshape(dims)
            elif op == "bmm_dx":
                result = self._matrix(xs[0], xs[1].transpose(-2, -1))
            elif op == "bmm_dw":
                result = self._matrix(xs[1].transpose(-2, -1), xs[0])
            elif op == "conv2d":
                result = torch.nn.functional.conv2d(xs[0], xs[1], xs[2] if len(xs) == 3 else None,
                                                    stride=attrs["stride"], padding=attrs["padding"],
                                                    dilation=attrs["dilation"], groups=attrs.get("groups", 1))
            elif op == "conv2d_dx":
                result = torch.nn.grad.conv2d_input(dims, xs[1], xs[0], stride=attrs["stride"],
                                                    padding=attrs["padding"], dilation=attrs["dilation"], groups=attrs.get("groups", 1))
            elif op == "conv2d_dw" and attrs.get("splits", 1) > 1:
                # Partial z sums the reduction terms (n, oh, ow) in chunk z.
                splits, kh, kw = attrs["splits"], dims[-2], dims[-1]
                columns = torch.nn.functional.unfold(xs[1], (kh, kw), dilation=attrs["dilation"],
                                                     padding=attrs["padding"], stride=attrs["stride"])
                columns = columns.permute(1, 0, 2).reshape(columns.shape[1], -1)
                gradient = xs[0].permute(1, 0, 2, 3).reshape(xs[0].shape[1], -1)
                terms = gradient.shape[1]
                groups = attrs.get("groups", 1)
                columns = columns.reshape(groups, -1, terms)
                gradient = gradient.reshape(groups, -1, terms)
                chunk = -(-terms // splits)
                result = torch.stack([
                    self._matrix(gradient[..., z*chunk:(z+1)*chunk],
                                 columns[..., z*chunk:(z+1)*chunk].transpose(-2, -1))
                    for z in range(splits)
                ]).reshape(dims)
            elif op == "conv2d_dw":
                result = torch.nn.grad.conv2d_weight(xs[1], dims, xs[0], stride=attrs["stride"],
                                                     padding=attrs["padding"], dilation=attrs["dilation"], groups=attrs.get("groups", 1))
            elif op == "bias_grad":
                result = xs[0].sum(dim=0)
            elif op == "relu":
                result = torch.relu(xs[0])
            elif op == "relu_backward":
                result = xs[0] * (xs[1] > 0)
            elif op == "sigmoid":
                result = torch.sigmoid(xs[0])
            elif op == "sigmoid_backward":
                result = xs[0] * (1 - xs[1]) * xs[1]
            elif op == "embedding":
                result = torch.nn.functional.embedding(xs[0],xs[1])
            elif op == "embedding_bag":
                result = torch.nn.functional.embedding_bag(xs[0], xs[2], xs[1], **attrs)
            elif op == "embedding_bag_grad":
                result = torch.zeros(dims)
                for bag in range(xs[2].shape[0]):
                    begin = int(xs[1][bag])
                    end = int(xs[1][bag+1]) if bag+1 < xs[1].numel() else xs[0].numel()
                    if end > begin:
                        seed = xs[2][bag] / (end-begin) if attrs["mode"] == "mean" else xs[2][bag]
                        result.index_add_(0, xs[0][begin:end], seed.expand(end-begin, -1))
            elif op == "embedding_grad":
                result = torch.zeros(dims)
                result.index_add_(0,xs[0].reshape(-1),xs[1].reshape(-1,dims[1]))
            elif op == "gather":
                result = torch.gather(xs[0], attrs["dim"], xs[1])
            elif op == "gather_backward":
                result = xs[0].new_zeros(dims).scatter_add_(attrs["dim"], xs[1], xs[0])
            elif op == "index_select_mask":
                width, pitch = dims
                index = torch.where(xs[0] < 0, xs[0] + width, xs[0]) if attrs["wrap_negative"] else xs[0]
                picks = torch.arange(index.numel())
                words = (index.numel() + 31) // 32
                summary = pitch != words
                result = index.new_zeros(dims)
                result.flatten().scatter_add_(0, index * pitch + picks // 32 + summary, 1 << (picks % 32))
                if summary:
                    result[:, 0] = ((result[:, 1:] != 0).long() << torch.arange(words)).sum(1)
            elif op == "shortlist_grad":
                seeds, index, mask = xs
                width = mask.shape[0]
                index = torch.where(index < 0, index + width, index) if attrs["wrap_negative"] else index
                seeds = seeds.reshape(dims)
                dense = seeds.new_zeros((dims[0], width)).index_add_(1, index, seeds)
                result = dense.index_select(1, index)
            elif op in ("index_sum", "index_sum_sorted"):
                if op == "index_sum_sorted" and bool((xs[1][1:] < xs[1][:-1]).any()):
                    raise ValueError("indexed accumulation requires ascending indices")
                result = xs[0].new_zeros(dims).index_add_(attrs["dim"], xs[1], xs[0])
            elif op == "scatter_add":
                result = xs[2].scatter_add(attrs["dim"], xs[1], xs[0])
            elif op == "cumprod":
                result = xs[0].cumprod(attrs["dim"])
            elif op == "cumprod_backward":
                axis = attrs["dim"]
                adjoint, values, prefix = [x.movedim(axis, -1) for x in xs]
                gradient = torch.empty_like(values)
                carry = torch.zeros_like(values[..., 0])
                for i in reversed(range(values.shape[-1])):
                    upstream = carry + adjoint[..., i]
                    gradient[..., i] = upstream * prefix[..., i - 1] if i else upstream
                    carry = upstream * values[..., i]
                result = gradient.movedim(-1, axis)
            elif op == "argsort_pass":
                order, (span, stride) = xs[1], xs[2].tolist()
                keys = xs[0].movedim(attrs["dim"], -1)
                width = keys.shape[-1]
                keys = keys.reshape(order.shape[0], width)
                slots = torch.arange(order.shape[1])
                peer = order.index_select(1, slots ^ stride)
                if keys.dtype == torch.int64:
                    limits = torch.iinfo(keys.dtype)
                    pad = limits.min if attrs["descending"] else limits.max
                else:
                    pad = float("-inf" if attrs["descending"] else "inf")
                first = torch.where(order < width, keys.gather(1, order.clamp(max=width - 1)), pad)
                second = torch.where(peer < width, keys.gather(1, peer.clamp(max=width - 1)), pad)
                earlier = first > second if attrs["descending"] else first < second
                earlier |= (first == second) & (order < peer)
                later_slot = ((slots & span) != 0) ^ ((slots & stride) != 0)
                result = torch.where(earlier ^ later_slot, order, peer)
            elif op == "argsort_layout":
                axis = attrs["dim"]
                layout = [*dims[:axis], *dims[axis + 1:], dims[axis]]
                result = xs[0][:, :dims[axis]].reshape(layout).movedim(-1, axis)
            elif op == "mask_prefix_step":
                stride = attrs["stride"]
                result = xs[0] + torch.nn.functional.pad(xs[0][:-stride], (stride, 0))
            elif op == "masked_indices":
                if int(xs[0][-1]) != dims[0]:
                    raise ValueError("Boolean selection length differs from the compiled example shape")
                result = torch.searchsorted(xs[0], torch.arange(dims[0], dtype=torch.int64), right=True)
            elif op == "boolean_guard":
                from .fx_shapes import guard_boolean
                result = guard_boolean(xs[0], attrs["expected"])
            elif op in ("index_select", "index_select_backward"):
                axis = attrs["dim"]
                index = xs[1]
                if attrs["wrap_negative"]:
                    width = xs[0].shape[axis] if op == "index_select" else dims[axis]
                    index = torch.where(index < 0, index + width, index)
                if op == "index_select":
                    result = xs[0].index_select(axis, index)
                else:
                    result = xs[0].new_zeros(dims).index_add_(axis, index, xs[0])
            elif op == "sum_to":
                result = xs[0].sum_to_size(dims)
            elif op == "broadcast_to":
                result = xs[0].expand(dims).contiguous().clone()
            elif op == "i64_add":
                result = xs[0] + xs[1]
            elif op == "i64_sub":
                result = xs[0] - xs[1]
            elif op == "i64_mul":
                result = xs[0] * xs[1]
            elif op == "i64_xor":
                result = xs[0] ^ xs[1]
            elif op == "i64_compare":
                result = getattr(torch, attrs["relation"])(xs[0], xs[1]).float()
            elif op == "i64_narrow":
                result = xs[0].to(torch.int32).to(torch.int64)
            elif op == "i64_remainder":
                result = xs[0].remainder(attrs["divisor"])
            elif op == "i64_abs":
                result = xs[0].abs()
            elif op == "i64_clamp":
                result = xs[0].clamp(attrs["min"], attrs["max"])
            elif op == "one_hot":
                result = torch.nn.functional.one_hot(xs[0], num_classes=dims[-1])
            elif op == "broadcast_add":
                result = xs[0]+xs[1]
            elif op == "broadcast_mul":
                result = xs[0]*xs[1]
            elif op == "broadcast_affine":
                result = xs[0] * xs[1] + xs[2]
            elif op == "broadcast_center_affine":
                result = (xs[0] + xs[3]) * xs[1] + xs[2]
            elif op == "masked_softmax":
                mask = (torch.ones(xs[0].shape[-2:],dtype=torch.bool).tril() if attrs["causal"] else xs[1] if len(xs)>1 else torch.ones_like(xs[0],dtype=torch.bool))
                masked=xs[0].masked_fill(~mask,-float("inf"))
                result=torch.nan_to_num(torch.softmax(masked,dim=-1),nan=0.0)
            elif op == "add":
                result = xs[0] + (xs[1] if len(xs) == 2 else attrs["scalar"])
            elif op == "mul":
                result = xs[0] * (xs[1] if len(xs) == 2 else attrs["scalar"])
            elif op in ("sqrt", "rsqrt"):
                result = getattr(torch, op)(xs[0])
            elif op == "divide":
                result = xs[0] / xs[1]
            elif op in ("basic_slice", "basic_slice_backward"):
                index = tuple(None if item is None else item if type(item) is int else
                              slice(item[0], item[0]+item[1]*item[2], item[1]) for item in attrs["index"])
                if op == "basic_slice":
                    result = xs[0][index].contiguous().clone()
                else:
                    result = torch.zeros(dims, dtype=torch.float32)
                    result[index] = xs[0]
            elif op in ("copy", "detach"):
                result = xs[0].reshape(dims).contiguous().clone()
            elif op == "batch_norm_counter":
                result = xs[0] + 1
            elif op == "batch_norm_running":
                momentum = attrs["momentum"]
                if momentum is None:
                    momentum = 1 / int(xs[2])
                result = xs[0] * (1 - momentum) + (xs[1] * attrs["correction"]) * momentum
            elif op == "transpose2d":
                result = xs[0].t().contiguous()
            elif op == "permute":
                result = xs[0].permute(attrs["axes"]).contiguous()
            elif op in POINTWISE_OPS:
                result = pointwise_reference(op, xs, attrs)
            elif op in POOL_OPS:
                result = pool_reference(op, xs, attrs, dims)
            elif op == "softmax":
                result = torch.softmax(xs[0], dim=-1)
            elif op == "softmax_backward":
                result = xs[1] * (xs[0] - (xs[0] * xs[1]).sum(dim=-1, keepdim=True))
            elif op == "gelu":
                result = torch.nn.functional.gelu(xs[0], approximate="tanh")
            elif op == "gelu_backward":
                x = xs[1]
                u = math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)
                t = torch.tanh(u)
                derivative = 0.5 * (1+t) + 0.5*x*(1-t*t)*math.sqrt(2/math.pi)*(1+3*0.044715*x*x)
                result = xs[0] * derivative
            elif op == "layernorm":
                result = torch.nn.functional.layer_norm(xs[0], (xs[0].shape[-1],), eps=attrs["epsilon"])
            elif op == "layernorm_backward":
                dy, x = xs
                centered = x - x.mean(dim=-1, keepdim=True)
                inverse = torch.rsqrt((centered*centered).mean(dim=-1, keepdim=True) + attrs["epsilon"])
                normalized = centered * inverse
                result = inverse * (dy-dy.mean(dim=-1, keepdim=True)-normalized*(dy*normalized).mean(dim=-1, keepdim=True))
            elif op in ("channel_affine", "channel_mul"):
                result = xs[0] * xs[1]
                if len(xs) == 3:
                    result = result + xs[2]
            elif op == "channel_grad":
                result = (xs[0]*xs[1]).reshape(-1, xs[0].shape[-1]).sum(dim=0)
            elif op == "channel_sum":
                result = xs[0].reshape(-1, xs[0].shape[-1]).sum(dim=0)
            elif op == "concat":
                result = torch.cat(xs, dim=attrs["axis"])
            elif op == "slice_axis":
                result = xs[0].narrow(attrs["axis"], attrs["start"], dims[attrs["axis"]]).contiguous()
            elif op == "fill":
                result = torch.full(dims, float(attrs.get("value", 1.0)), dtype=torch.float32)
            elif op == "pad":
                pad_seq = [v for pair in reversed(attrs["padding"]) for v in pair]
                result = torch.nn.functional.pad(xs[0], pad_seq, mode="constant", value=float(attrs["value"]))
            elif op == "pad_backward":
                slc = tuple(slice(l, xs[0].shape[i] - r) for i, (l, r) in enumerate(attrs["padding"]))
                result = xs[0][slc].contiguous().clone()
            elif op in ("tril", "triu"):
                result = getattr(torch, op)(xs[0], diagonal=attrs["diagonal"]).contiguous()
            elif op == "repeat":
                result = xs[0].repeat(*attrs["repeats"]).contiguous()
            elif op == "repeat_backward":
                reps = attrs["repeats"]
                interleaved = [v for pair in zip(reps, dims) for v in pair]
                result = xs[0].reshape(interleaved).sum(dim=tuple(range(0, 2 * len(dims), 2))).contiguous()
            elif op == "cast":
                target_dtype = {"f32": torch.float32, "i64": torch.int64, "bool": torch.bool}[
                    self.plan["buffers"][out].get("dtype", "f32")]
                if xs[0].dtype == torch.float32 and target_dtype == torch.int64:
                    result = xs[0].to(torch.int32).to(torch.int64)
                else:
                    result = xs[0].to(target_dtype)
            elif op in ("dropout_rng", "dropout_rng_backward"):
                mask = _philox_dropout_mask(
                    xs[0].numel(), attrs["p"], attrs["seed"], attrs["op_salt"],
                    self._forward_rng_step, torch,
                ).reshape(dims)
                inv_keep = torch.tensor(1.0 / (1.0 - float(attrs["p"])), dtype=torch.float32).item()
                result = torch.where(mask, xs[0] * inv_keep, torch.zeros_like(xs[0]))
            elif op == NORMAL_OP:
                result = _philox_normal(dims, attrs, self._forward_rng_step, torch)
            elif op == "inv_valid":
                ign = attrs["ignore_index"]
                valid = int((xs[0] != ign).sum().item())
                result = torch.full(dims, 1.0 / max(1, valid), dtype=torch.float32)
            elif op == "ce_mean":
                result = (xs[0].sum() * xs[1].reshape(())).reshape(dims)
            elif op == "mse":
                result = ((xs[0] - xs[1]) ** 2).mean().reshape(dims)
            elif op == "mse_partials":
                from .kernels_mse import MSE_TILE
                squares = (xs[0] - xs[1]).square().flatten()
                padded = torch.nn.functional.pad(squares, (0, dims[0] * MSE_TILE - squares.numel()))
                result = padded.reshape(dims[0], MSE_TILE).sum(dim=1)
            elif op == "mse_finish":
                result = (xs[0].sum() / attrs["count"]).reshape(dims)
            elif op == "mse_grad":
                result = (xs[0] - xs[1]) * (2 / xs[0].numel())
                if len(xs) == 3:
                    result = result * xs[2]
            elif op == "sgd":
                result = xs[0] - attrs["lr"] * xs[1]
            else:
                raise ModelGraphError(f"mathematical reference has no formula for {op!r}")
            self.state[out] = self._check(result, self.plan["buffers"][out])

    def forward(self, inputs):
        if isinstance(inputs, (tuple, list)):
            if len(inputs) != len(self.plan["inputs"]):
                raise ModelGraphError("mathematical reference input count differs from capture")
            inputs = dict(zip((x["name"] for x in self.plan["inputs"]), inputs))
        if set(inputs) != {x["name"] for x in self.plan["inputs"]}:
            raise ModelGraphError("mathematical reference input names differ from capture")
        if self.plan.get("complex_inputs"):
            from .spectral import physical_inputs
            inputs = physical_inputs(self.plan, inputs, self.torch)
        with self.torch.no_grad():
            self._forward_rng_step = self._rng_step
            self._rng_step += 1
            ragged_indices = {d["indices"] for d in self.plan.get("ragged_domains", [])}
            self.state = {**self.weights,
                          **self.constants,
                          **{s["name"]: self._check(inputs[s["name"]], s, allow_ragged_1d=s["name"] in ragged_indices)
                             for s in self.plan["inputs"]}}
            self._steps(self.plan["steps"])
            for name, updated in self.plan.get("state_updates", {}).items():
                self.weights[name].copy_(self.state[updated])
        return {name: self.state[name] for name in self.plan["outputs"]}

    def backward(self, seeds=None, *, zero_missing=False):
        if self.state is None:
            raise ModelGraphError("mathematical backward requires a forward state")
        seeds = seeds or {}
        backward = self.plan["backward"]
        if set(seeds) - set(backward["seed_grads"]):
            raise ModelGraphError("mathematical reference received an unknown output derivative")
        with self.torch.no_grad():
            for output, seed in backward["seed_grads"].items():
                spec = self.plan["buffers"][seed]
                if output in seeds:
                    value = self._check(seeds[output], spec)
                elif zero_missing or math.prod(spec["shape"]) == 1:
                    value = self.torch.full(spec["shape"], 0.0 if zero_missing else 1.0)
                else:
                    raise ModelGraphError("non-scalar mathematical backward needs an explicit output derivative")
                self.state[seed] = value
            self._steps(backward["steps"])
        return {"inputs": {name: self.state[value] for name, value in backward["grad_inputs"].items()},
                "parameters": {name: self.state[value] for name, value in backward["grad_parameters"].items()}}

    def train_step(self, inputs, target, lr=0.01):
        loss_name = self.plan.get("loss_output") or (
            self.plan["outputs"][0] if len(self.plan["outputs"]) == 1 else None
        )
        if loss_name is None or "training" in self.plan:
            raise ModelGraphError("reference train_step requires a selected loss output and a base model plan")
        if type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0:
            raise ModelGraphError("SGD learning rate must be finite and nonnegative")
        outputs = self.forward(inputs)
        name, prediction = loss_name, outputs[loss_name]
        ce=self.plan.get("loss")=="cross_entropy"
        self._check(target, {"shape": list(prediction.shape[:-1]), "dtype": "i64"} if ce else self.plan["buffers"][name])
        with self.torch.no_grad():
            if ce:
                flat_logits = prediction.reshape(-1, prediction.shape[-1])
                flat_target = target.reshape(-1)
                ign = self.plan.get("ignore_index")
                ls = float(self.plan.get("label_smoothing", 0.0))
                loss = self.torch.nn.functional.cross_entropy(
                    flat_logits,
                    flat_target,
                    ignore_index=(-100 if ign is None else int(ign)),
                    label_smoothing=ls,
                )
                probs = self.torch.softmax(flat_logits, dim=-1)
                width = flat_logits.shape[-1]
                one_hot = self.torch.zeros_like(probs)
                if ign is None:
                    one_hot.scatter_(1, flat_target.unsqueeze(1), 1.0 - ls)
                    if ls > 0.0:
                        one_hot = one_hot + ls / width
                    seed = ((probs - one_hot) / flat_logits.shape[0]).reshape(prediction.shape)
                else:
                    valid_mask = flat_target != int(ign)
                    safe_target = self.torch.where(valid_mask, flat_target, self.torch.zeros_like(flat_target))
                    one_hot.scatter_(1, safe_target.unsqueeze(1), 1.0 - ls)
                    if ls > 0.0:
                        one_hot = one_hot + ls / width
                    denom = max(1, int(valid_mask.sum().item()))
                    seed_flat = ((probs - one_hot) / denom) * valid_mask.unsqueeze(1).to(probs.dtype)
                    seed = seed_flat.reshape(prediction.shape)
            else:
                difference = prediction - target
                loss = (difference * difference).mean()
                seed = difference * (2 / difference.numel())
            gradients = self.backward({name: seed}, zero_missing=(len(outputs) > 1))
            clip_norm = self.plan.get("clip_grad_norm")
            if clip_norm is not None and gradients["parameters"]:
                total_sq = sum((g * g).sum() for g in gradients["parameters"].values())
                total_norm = self.torch.sqrt(total_sq)
                coef = self.torch.clamp(float(clip_norm) / (total_norm + 1e-6), max=1.0)
                for parameter in list(gradients["parameters"]):
                    gradients["parameters"][parameter] = gradients["parameters"][parameter] * coef
            from .optimizer import optimizer_options,torch_optimizer_kwargs
            options=optimizer_options(self.plan.get("optimizer",{}))
            if options=={"name":"sgd"}:
                for parameter,gradient in gradients["parameters"].items():self.weights[parameter]=self.weights[parameter]-lr*gradient
            else:
                if self._optimizer is None:
                    cls={"sgd":self.torch.optim.SGD,"adam":self.torch.optim.Adam,"adamw":self.torch.optim.AdamW}[options["name"]]
                    self._optimizer=cls(list(self.weights.values()),lr=lr,foreach=False,**torch_optimizer_kwargs(options))
                for group in self._optimizer.param_groups:group["lr"]=lr
                for parameter,gradient in gradients["parameters"].items():self.weights[parameter].grad=gradient
                self._optimizer.step();self._optimizer.zero_grad(set_to_none=True)
        return {"loss": loss, "outputs": outputs, "prediction": prediction, "gradients": gradients}
