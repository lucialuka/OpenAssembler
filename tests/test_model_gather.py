"""Gather capture, derivative, and device index bounds."""
import struct
from dataclasses import replace
from itertools import count, product

import pytest

from openassembler.build import generate
from openassembler.emu.machine import Launch, Machine, Memory
from openassembler.emu.program import load_listing
from openassembler.modelfront.kernels import emit_kernel
from openassembler.ptx.parse import parse_module
from tests.backend_harness import listing


def _emulate(kernel, packed_inputs, size, *, status=False):
    program = parse_module(f".version 8.7\n.target sm_80\n.address_size 64\n{kernel.ptx}")
    code, labels, *_ = generate(program.kernels[kernel.name], "sm_80", "opt")
    memory = Memory()
    addresses = count(0x100000, 0x100000)
    args = []
    for value in packed_inputs:
        address = next(addresses)
        memory.write_bytes(address, value)
        args.append(address)
    output, flag = next(addresses), next(addresses)
    memory.write_bytes(output - 8, b"\xa5" * (size + 16))
    args.append(output)
    if status:
        memory.write(flag, 4, 0)
        args.append(flag)
    launch = Launch(block=(kernel.threads, 1, 1), grid=kernel.grid,
                    params=struct.pack(f"<{len(args)}Q", *args), poison=0xDEADBEEF)
    executable = load_listing(listing(code, labels))
    for block_id in product(*(range(dim) for dim in kernel.grid)):
        Machine(executable, replace(launch, ctaid=block_id), memory).run()
    assert memory.read(output - 8, 8) == memory.read(output + size, 8) == 0xa5a5a5a5a5a5a5a5
    data = bytes(memory.read(output + i, 1) for i in range(size))
    return data, memory.read(flag, 4) if status else 0


@pytest.mark.parametrize("dtype,fmt", [("f32", "f"), ("i64", "q"), ("bool", "B")])
def test_gather_kernel_preserves_storage_and_checks_full_int64_indices(dtype, fmt):
    import math

    out = {"shape": [2, 2], "dtype": dtype}
    kernel = emit_kernel("gather", [{"shape": [2, 3], "dtype": dtype}, {"shape": [2, 2], "dtype": "i64"}],
                         out, {"dim": -1})
    source = [1, 0, 1, 0, 0, 1] if dtype == "bool" else [11, 12, 13, 21, 22, 23]
    data, status = _emulate(kernel, [struct.pack(f"<6{fmt}", *source),
                                    struct.pack("<4q", 1, -1, 2, 1 << 32)], struct.calcsize(f"<4{fmt}"),
                            status=True)
    values = struct.unpack(f"<4{fmt}", data)
    assert status == 1 and values[0] == source[1] and values[2] == source[5]
    if dtype == "f32":
        assert math.isnan(values[1]) and math.isnan(values[3])
    else:
        assert values[1] == values[3] == 0


def test_gather_gradient_accumulates_duplicates_and_zeros_unselected_cells():
    spec = {"shape": [1, 3, 2]}
    index = {"shape": [1, 3, 2], "dtype": "i64"}
    kernel = emit_kernel("gather_backward", [spec, index], {"shape": [2, 2, 3]}, {"dim": 1})
    values = (1e20, 1.0, -1e20, 2.0, 1.0, 4.0)
    data, _ = _emulate(kernel, [struct.pack("<6f", *values), struct.pack("<6q", 1, 0, 1, 1, 1, 0)], 48)
    assert struct.unpack("<12f", data) == (0, 5, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("dtype,fmt", [("f32", "f"), ("i64", "q"), ("bool", "B")])
def test_index_select_wraps_negative_ids_and_checks_full_int64(dtype, fmt):
    import math

    source = (1, 0, 0, 1, 1, 1) if dtype == "bool" else (7, 9, 11, 13, 17, 19)
    ids = (-3, -1, 1, -4, 1 << 32, -(1 << 63), 3)
    kernel = emit_kernel("index_select", [{"shape": [1, 3, 2], "dtype": dtype},
                                          {"shape": [len(ids)], "dtype": "i64"}],
                         {"shape": [1, len(ids), 2], "dtype": dtype}, {"dim": 1, "wrap_negative": True})
    fmt_out = f"<{len(ids) * 2}{fmt}"
    data, status = _emulate(kernel, [struct.pack(f"<6{fmt}", *source), struct.pack(f"<{len(ids)}q", *ids)],
                            struct.calcsize(fmt_out), status=True)
    result = struct.unpack(fmt_out, data)
    assert status == 1 and result[:6] == (*source[:2], *source[4:], *source[2:4])
    assert all(math.isnan(x) if dtype == "f32" else x == 0 for x in result[6:])


def test_index_select_mask_and_gradient_keep_pick_order_across_words():
    ids = [-(1 << 63)] * 66
    ids[0], ids[32], ids[-1], ids[22] = 1, -2, 1, 2
    mask_shape = {"shape": [3, 4], "dtype": "i64"}
    index_shape = {"shape": [len(ids)], "dtype": "i64"}
    mask = emit_kernel("index_select_mask", [index_shape], mask_shape, {"wrap_negative": True})
    raw = struct.pack(f"<{len(ids)}q", *ids)
    masks, _ = _emulate(mask, [raw], 96)
    assert struct.unpack("<12q", masks) == (0, 0, 0, 0, 7, 1, 1, 2, 1, 1 << 22, 0, 0)
    grad = [17.0] * (len(ids) * 2)
    grad[0:2], grad[64:66], grad[-2:], grad[44:46] = [1e20, 2.0], [-1e20, -3.0], [1.0, 0.5], [4.0, 8.0]
    for inputs in ([{"shape": [1, len(ids), 2]}, index_shape],
                   [{"shape": [1, len(ids), 2]}, index_shape, mask_shape]):
        kernel = emit_kernel("index_select_backward", inputs, {"shape": [1, 3, 2]},
                             {"dim": 1, "wrap_negative": True})
        packed = [struct.pack(f"<{len(grad)}f", *grad), raw]
        if len(inputs) == 3:
            packed.append(masks)
        actual, _ = _emulate(kernel, packed, 24)
        assert struct.unpack("<6f", actual) == (0, 0, 1, -0.5, 4, 8)


@pytest.mark.parametrize("form", ["brackets", "function", "method"])
def test_index_select_captures_both_apis_and_bracket_indexing(form):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference

    class Select(torch.nn.Module):
        def forward(self, x, index):
            if form == "brackets":
                return x[..., index, :]
            if form == "method":
                return x.index_select(-2, index)
            return torch.index_select(input=x, dim=1, index=index)

    x = torch.arange(2 * 5 * 19, dtype=torch.float32).reshape(2, 5, 19).requires_grad_()
    ids = torch.arange(35) % 5
    if form == "brackets":
        ids[1::2] -= 5
    model = Select()
    plan = capture_model(model, (x, ids))
    _, steps, _ = prepare(plan)
    assert [step["kernel"] for step in steps] == ["index_select", "index_select_mask", "index_select_backward"]
    assert plan["index_domains"] == [{"name": "index", "lower": -5 if form == "brackets" else 0, "upper": 5}]
    oracle = CPUReference(plan, {})
    output = plan["outputs"][0]
    expected = model(x, ids)
    torch.testing.assert_close(oracle.forward((x, ids))[output], expected, atol=0, rtol=0)
    seed = (torch.arange(expected.numel()) % 23).reshape_as(expected).float() / 8
    gradient, = torch.autograd.grad(expected, x, seed)
    torch.testing.assert_close(oracle.backward({output: seed})["inputs"]["x"], gradient, atol=0, rtol=0)


def test_boolean_selection_profiles_lengths_and_reuses_indices():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import ModelGraphError, capture_model
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference

    class Select(torch.nn.Module):
        def forward(self, x, y, mask):
            mask = mask > 0.
            selected = x[mask]
            return selected[:min(selected.shape[0], 2)], y[mask]

    model = Select().eval()
    x = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    y = torch.arange(5, dtype=torch.float32)
    first = torch.tensor([-1., 2., -3., 4., 5.])
    second = torch.tensor([1., -2., 3., 4., -5.])
    wrong = torch.tensor([-1., -2., -3., 4., 5.])
    plan = capture_model(model, (x, y, first), mask_examples=[(x, y, second)])
    _, steps, _ = prepare(plan)
    assert sum(step["kernel"] == "masked_indices" for step in steps) == 1
    reference = CPUReference(plan, {})
    for mask in (first, second):
        actual = reference.forward((x, y, mask))
        for name, expected in zip(plan["outputs"], model(x, y, mask), strict=True):
            torch.testing.assert_close(actual[name], expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="Boolean selection length"):
        reference.forward((x, y, wrong))
    with pytest.raises(ModelGraphError, match="Boolean selection length differs"):
        capture_model(model, (x, y, first), mask_examples=[(x, y, wrong)])


def test_mask_prefix_and_exact_count_guard_write_bounded_indices():
    source = {"shape": [5], "dtype": "i64"}
    raw = struct.pack("<5q", 0, 1, 0, 1, 1)
    for stride in (1, 2, 4):
        kernel = emit_kernel("mask_prefix_step", [source], source, {"stride": stride})
        raw, _ = _emulate(kernel, [raw], len(raw))
    assert struct.unpack("<5q", raw) == (0, 1, 1, 2, 3)
    for count, expected, status in [(3, (1, 3, 4), 0), (2, (0, 0), 3)]:
        kernel = emit_kernel("masked_indices", [source], {"shape": [count], "dtype": "i64"}, {})
        actual, flag = _emulate(kernel, [raw], count * 8, status=True)
        assert struct.unpack(f"<{count}q", actual) == expected
        assert flag == status


def test_boolean_branch_and_leading_axes_are_guarded_together():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import ModelGraphError, capture_model
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference

    class Filter(torch.nn.Module):
        def forward(self, x, score):
            mask = score > 0.
            if bool(mask.any()):
                return x[mask].sum(dim=0)
            return x.sum(dim=(0, 1)) * 0

    model = Filter().eval()
    x = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    a = torch.tensor([[1., -1., -2.], [2., 3., -3.]])
    b = torch.tensor([[-1., 1., 2.], [-2., 3., -3.]])
    bad = -torch.ones_like(a)
    plan = capture_model(model, (x, a), mask_examples=[(x, b)])
    _, prepared, _ = prepare(plan)
    assert any(step["kernel"] == "boolean_guard" for step in prepared)
    oracle = CPUReference(plan, {})
    for score in (a, b):
        torch.testing.assert_close(oracle.forward((x, score))[plan["outputs"][0]], model(x, score))
    with pytest.raises(ValueError, match="Boolean branch condition differs from the compiled example"):
        oracle.forward((x, bad))
    with pytest.raises(ModelGraphError, match="Boolean branch condition differs across the example batches"):
        capture_model(model, (x, a), mask_examples=[(x, bad)])
    for expected, value, status in [(True, 1, 0), (False, 1, 5)]:
        scalar = {"shape": [], "dtype": "bool"}
        guard = emit_kernel("boolean_guard", [scalar], scalar, {"expected": expected})
        got, flag = _emulate(guard, [bytes([value])], 1, status=True)
        assert got == bytes([value]) and flag == status


def test_int64_order_uses_full_values_and_respects_int32_narrowing():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference

    class Order(torch.nn.Module):
        def forward(self, keys, mask):
            picked = keys[(mask,)]
            return picked.argsort(stable=True), picked.int().long()

    keys = torch.tensor([[1 << 40, -(1 << 63), 0], [(1 << 63) - 1, 1 << 40, -(1 << 40)]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    model = Order().eval()
    plan = capture_model(model, (keys, mask), mask_examples=[])
    prepare(plan)
    actual = CPUReference(plan, extract_weights(model, plan)).forward((keys, mask))
    for name, expected in zip(plan["outputs"], model(keys, mask), strict=True):
        torch.testing.assert_close(actual[name], expected, atol=0, rtol=0)


@pytest.mark.parametrize("width", [516, 517])
def test_gather_wide_fibers_preserve_order_and_zero_each_row(width):
    index_shape = [2, 1, 7]
    output_shape = [2, 1, width]
    specs = [{"shape": index_shape}, {"shape": index_shape, "dtype": "i64"}]
    kernel = emit_kernel("gather_backward", specs, {"shape": output_shape}, {"dim": -1, "wide_fiber": True})
    indices = (width - 1, -1, width - 1, 1 << 32, width - 1, 0, width) * 2
    values = (1e20, 17, -1e20, 19, 1, 2, 23, 3, 41, 5, 43, 7, 11, 47)
    data, _ = _emulate(kernel, [struct.pack("<14f", *values), struct.pack("<14q", *indices)], 8 * width)
    assert struct.unpack(f"<{2 * width}f", data) == (2, *([0] * (width - 2)), 1,
                                                    11, *([0] * (width - 2)), 15)


def test_wide_gather_plan_only_applies_to_uncropped_final_axis():
    from openassembler.modelfront.kernels_indexing import gather_backward_policy

    assert gather_backward_policy((2, 32, 8192), (2, 32, 16), 2) == {"wide_fiber": True}
    assert gather_backward_policy((2, 32, 8192), (2, 31, 16), 2) == {}
    assert gather_backward_policy((2, 32, 8192), (2, 32, 33), 2) == {}


def test_selected_input_gradient_retains_fma_order_and_falls_back_for_negative_zero():
    gradient = [0.0] * 17
    gradient[1], gradient[3], gradient[5], gradient[7] = 1.0, 1.0, 1.0, 0.25
    weight = [0.0] * (17 * 2)
    tiny = struct.unpack("<f", b"\x01\x00\x00\x80")[0]
    weight[2], weight[6], weight[10], weight[15] = 1e20, -1e20, 1.0, tiny
    index = (5, 3, 1, 1, 7, 1 << 32, -1)
    gradient_spec, weight_spec, out = {"shape": [1, 17]}, {"shape": [17, 2]}, {"shape": [1, 2]}
    kernel = emit_kernel("linear_dx_selected", [gradient_spec, weight_spec, {"shape": [1, 7], "dtype": "i64"},
                                                {"shape": [1], "dtype": "bool"}], out)
    data, _ = _emulate(kernel, [struct.pack("<17f", *gradient), struct.pack("<34f", *weight),
                                struct.pack("<7q", *index), b"\0"], 8)
    assert data == struct.pack("<2f", 1, 0)


@pytest.mark.parametrize("tile,unroll", [(8, None), (16, None), (32, None), (8, 4)])
def test_gather_shared_columns_preserve_order_and_guard_the_suffix_tail(tile, unroll):
    shape = [2, 3, 9]
    picked_shape = [2, 5, 9]
    values, indices = [], []
    for batch in range(2):
        for pick, seed in enumerate((1e20, -1e20, 1.0, 2.0, 4.0)):
            for col in range(9):
                values.append(seed if col == 0 else (batch + 1) * (pick + 1))
                indices.append(1 << 32 if col == 8 else col % 3)
    specs = [{"shape": picked_shape}, {"shape": picked_shape, "dtype": "i64"}]
    kernel = emit_kernel("gather_backward", specs, {"shape": shape},
                         {"dim": 1, "shared_columns": tile, "column_unroll": unroll})
    data, _ = _emulate(kernel, [struct.pack("<90f", *values), struct.pack("<90q", *indices)], 54 * 4)
    expected = [float(7 if col == 0 else 15 * (batch + 1)) if col < 8 and col % 3 == row else 0.0
                for batch in range(2) for row in range(3) for col in range(9)]
    assert struct.unpack("<54f", data) == tuple(expected)


@pytest.mark.parametrize("axis,method", [(0, False), (1, True), (-1, False)])
def test_gather_capture_and_reference_match_eager(axis, method):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference

    class Gather(torch.nn.Module):
        def forward(self, x, index):
            if method:
                return x.gather(axis, index)
            return torch.gather(input=x, dim=axis, index=index)

    generator = torch.Generator().manual_seed(7)
    model = Gather()
    x = torch.randn(3, 4, 7, generator=generator)
    lengths = [2, 3, 5]
    lengths[axis] = x.shape[axis] + 1
    indices = torch.randint(x.shape[axis], lengths, generator=generator)
    plan = capture_model(model, (x, indices))
    _, steps, kernels = prepare(plan)
    assert plan["index_domains"] == [{"name": "index", "lower": 0, "upper": x.shape[axis]}]
    assert [k["kernel"] for k in steps] == ["gather", "gather_backward"]
    assert kernels[steps[0]["entry"]].attrs == {"dim": axis % x.ndim, "dtype": "f32"}
    reference = CPUReference(plan, {})
    out = plan["outputs"][0]
    actual = reference.forward((x, indices))[out]
    expected = model(x.requires_grad_(), indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    seed = torch.randn_like(actual)
    gradient, = torch.autograd.grad(expected, x, seed)
    torch.testing.assert_close(reference.backward({out: seed})["inputs"]["x"], gradient)


def test_integer_gather_can_feed_an_embedding_from_a_registered_buffer():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference

    class GatherThenEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mapping", torch.tensor([[5, 1, 0], [2, 3, 4]]))
            self.embedding = torch.nn.Embedding(6, 4)

        def forward(self, index):
            return self.embedding(self.mapping.gather(1, index))

    model = GatherThenEmbed()
    index = torch.tensor([[0, 0], [2, 1]])
    plan = capture_model(model, index)
    prepare(plan)
    assert plan["buffers"][plan["steps"][0]["output"]]["dtype"] == "i64"
    assert [step["kernel"] for step in plan["backward"]["steps"]] == ["embedding_grad"]
    reference = CPUReference(plan, extract_weights(model, plan))
    torch.testing.assert_close(reference.forward((index,))[plan["outputs"][0]], model(index), rtol=0, atol=0)


@pytest.mark.parametrize("whole_depth", [False, True])
def test_selected_linear_handles_tile_tails_and_full_width_index_checks(whole_depth):
    import math

    torch = pytest.importorskip("torch")
    x = (torch.arange(3 * 64).reshape(3, 64) % 7 - 3).float() / 8
    weight = (torch.arange(17 * 64).reshape(17, 64) % 19 - 9).float() / 16
    bias = torch.arange(17).float() / 16
    index = (torch.arange(2 * 13).reshape(2, 13) * 7 % 17).long()
    index[0, 0], index[1, -1] = -1, 1 << 32
    tensors = (x, weight, bias, index)
    specs = [{"shape": list(t.shape), "dtype": "i64" if t is index else "f32"} for t in tensors]
    opts = {"picks_per_block": 4, "whole_depth": True} if whole_depth else {"picks_per_block": 8}
    kernel = emit_kernel("linear_gather", specs, {"shape": [2, 13]}, opts)
    packed = [struct.pack(f"<{t.numel()}{'q' if t is index else 'f'}", *t.flatten().tolist()) for t in tensors]
    data, status = _emulate(kernel, packed, 26 * 4, status=True)
    got = struct.unpack("<26f", data)
    expected = torch.nn.functional.linear(x, weight, bias)[:2].gather(1, index.clamp(0, 16))
    assert status == 1 and math.isnan(got[0]) and math.isnan(got[-1])
    assert got[1:-1] == tuple(expected.flatten().tolist()[1:-1])


@pytest.mark.parametrize("shape,width,expose,math_mode", [
    ((4, 128), 1024, False, "fp32"),
    ((2, 3, 128), 1024, False, "fp32"),
    ((2, 3, 128), 1024, True, "fp32"),
    ((2, 3, 128), 1024, False, "bf16_rne_f32_accum"),
    ((4, 32, 128), 8193, False, "fp32"),
    ((4, 9, 128), 8193, True, "fp32"),
])
def test_selected_linear_plan_preserves_observable_values_and_gradients(shape, width, expose, math_mode):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.modelfront.reference import CPUReference

    class Shortlist(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.project = torch.nn.Linear(128, width)

        def forward(self, features, index):
            scores = self.project(features)
            selected = scores.gather(-1, index)
            return (selected, scores) if expose else selected

    model = Shortlist()
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(shape, generator=generator)
    index = torch.randint(width, (*shape[:-1], 7), generator=generator)
    captured = capture_model(model, (x, index), math_mode=math_mode)
    plan = optimize_plan(captured, reuse_storage=True)
    _, steps, _ = prepare(plan)
    fused = not expose and math_mode == "fp32"
    sparse_backward = fused and width == 8193
    assert any(step["kernel"] == "linear_gather" for step in steps) is fused
    assert any(step["kernel"] == "linear_dx_selected" for step in steps) is sparse_backward
    assert any(step["kernel"] == "linear_dw_selected" for step in steps) is sparse_backward
    if fused:
        assert not any(step["phase"] == "forward" and step["kernel"] == "linear" for step in steps)
        assert plan["index_domains"] == [{"name": "index", "lower": 0, "upper": width}]
        assert (plan["backward"] != captured["backward"]) is sparse_backward
        original = {step["output"] for step in captured["steps"] if step["kernel"] == "linear"}
        assert not original & plan["buffers"].keys()

    weights = extract_weights(model, plan)
    before, after = CPUReference(captured, weights), CPUReference(plan, weights)
    expected, actual = before.forward((x, index)), after.forward((x, index))
    torch.testing.assert_close(actual, expected)
    seeds = {name: torch.ones_like(tensor) for name, tensor in expected.items()}
    torch.testing.assert_close(after.backward(seeds), before.backward(seeds))


@pytest.mark.parametrize("features,width,count,expose", [
    ((4, 8, 128), 4096, 7, False),
    ((16, 8, 128), 4096, 7, False),
    ((4, 32, 770), 4096, 129, False),
    ((8, 4, 130), 1024, 72, False),
    ((8, 4, 130), 1024, 72, True),
])
def test_shared_shortlist_preserves_signed_indices_and_derivatives(features, width, count, expose):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.modelfront.reference import CPUReference

    class SharedProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.project = torch.nn.Linear(features[-1], width)

        def forward(self, x, index):
            dense = self.project(x)
            selected = dense[..., index]
            return (selected, dense) if expose else selected

    model = SharedProjection()
    x = torch.randn(features) / 8
    index = torch.arange(count) % 4 * (width // 5) - width
    plan = capture_model(model, (x, index))
    optimized = optimize_plan(plan, reuse_storage=True)
    _, steps, _ = prepare(optimized)
    assert optimized["index_domains"] == [{"name": "index", "lower": -width, "upper": width}]
    forward = [step["kernel"] for step in steps if step["phase"] == "forward"]
    if count == 7:
        assert "linear_gather" in forward and "linear" not in forward
    else:
        assert forward.count("index_select") == (1 if expose else 2)
        linear, = (step for step in steps if step["kernel"] == "linear" and step["phase"] == "forward")
        assert optimized["buffers"][linear["output"]]["shape"][-1] == (width if expose else count)
        if count == 129:
            assert linear["attrs"] == {"forward_tile": "32x32x32", "vector_loads": False}
    backward = {step["kernel"] for step in steps if step["phase"] == "backward"}
    if width >= 4096 and features[0] * features[1] >= 128:
        assert {"linear_dw_expand", "bias_grad_expand", "shortlist_grad"} <= backward
        if count == 129:
            assert {"shortlist_matrix_seeds", "shortlist_matrix_weights", "linear_dx", "linear_dx_checked"} <= backward
        else:
            assert "linear_dx_compact" in backward
        assert "index_select_backward" not in backward
    elif width >= 4096:
        assert {"index_select_backward", "linear_dx_selected"} <= backward
    weights = extract_weights(model, plan)
    control, variant = CPUReference(plan, weights), CPUReference(optimized, weights)
    expected = control.forward((x, index))
    torch.testing.assert_close(variant.forward((x, index)), expected)
    seeds = {name: torch.randn_like(value) for name, value in expected.items()}
    torch.testing.assert_close(variant.backward(seeds), control.backward(seeds))
