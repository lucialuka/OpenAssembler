"""Native volume kernels and Fourier decompositions preserve eager derivatives."""
import pytest

torch = pytest.importorskip("torch")

from openassembler.modelfront.graph import ModelGraphError, capture_model, extract_weights, flatten_outputs
from openassembler.modelfront.kernels import prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.reference import CPUReference
from tests.test_model_operators import compare


def check_graph(model, inputs, *, inplace=False):
    plan = optimize_plan(capture_model(model, inputs, allow_inplace=inplace), reuse_storage=True)
    prepare(plan)
    ref = CPUReference(plan, extract_weights(model, plan))
    wanted = flatten_outputs(plan, model(*inputs))
    got = ref.forward(inputs)
    tol = {"atol": 3e-6, "rtol": 3e-5}
    seeds = {}
    for name in plan["outputs"]:
        torch.testing.assert_close(got[name], wanted[name].detach(), **tol)
        seeds[name] = torch.randn_like(wanted[name])
    torch.autograd.backward([wanted[name] for name in seeds], [seeds[name] for name in seeds])
    gradients = ref.backward(seeds)
    for item, x in zip(plan["inputs"], inputs, strict=True):
        if x.requires_grad:
            torch.testing.assert_close(gradients["inputs"][item["name"]], x.grad, **tol)
    params = dict(model.named_parameters())
    for spec in plan["parameters"]:
        if spec["target"] in params and params[spec["target"]].requires_grad:
            torch.testing.assert_close(gradients["parameters"][spec["name"]],
                                       params[spec["target"]].grad, **tol)
    return plan


@pytest.mark.parametrize("axis", [1, -2])
def test_nonlast_softmax_preserves_values_and_derivatives(axis):
    x = torch.randn(2, 3, 4, 5, requires_grad=True)
    check_graph(torch.nn.Softmax(dim=axis), (x,))


def test_complex64_inference_preserves_values_and_structure():
    from openassembler.modelfront.autograd import _restore

    class ComplexModel(torch.nn.Module):
        def forward(self, x):
            if x.is_cuda:
                return {"out": x}
            z = torch.complex(x.real.softmax(dim=1), -x.imag)
            return {"out": z, "same": z, "real": z.real}

    model = ComplexModel().eval()
    x = torch.randn(2, 3, 4, dtype=torch.complex64)
    with pytest.raises(ModelGraphError, match="control flow"):
        capture_model(model, (x,))
    plan = optimize_plan(capture_model(model, (x,), cpu_device_branches=True), reuse_storage=True)
    prepare(plan)
    assert plan["complex_inputs"] == {"x": [2, 3, 4]}
    assert all(spec["dtype"] != "c64" for spec in plan["buffers"].values())
    assert plan["cpu_device_branches"] is True
    ref = CPUReference(plan, {})
    actual = _restore(plan["output_structure"], ref.forward((x,)))
    expected = model(x)
    assert actual["out"] is actual["same"]
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key])
    assert len(flatten_outputs(plan, expected)) == 2
    with pytest.raises(ValueError, match="contiguous complex64 tensor"):
        ref.forward((x.real.contiguous(),))
    with pytest.raises(ModelGraphError, match="no longer aliases"):
        flatten_outputs(plan, {**expected, "same": expected["out"].clone()})


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("dims", [(-1,), (1, 2), (2, 0, 1)])
def test_real_fft_and_inverse_paired_components(norm, dims):
    class Spectrum(torch.nn.Module):
        def forward(self, x):
            freq = torch.fft.rfftn(x, dim=dims, norm=norm)
            re_im = torch.view_as_real(freq)
            freq = torch.view_as_complex(re_im)
            return freq.real, freq.imag, torch.fft.irfftn(
                freq, s=tuple(x.shape[d] for d in dims), dim=dims, norm=norm)

    torch.manual_seed(121)
    check_graph(Spectrum(), (torch.randn(3, 5, 6, requires_grad=True),))


def test_complex_scratch_uses_multiple_static_slices_and_einsum():
    class Filter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.taps = torch.nn.Parameter(torch.randn(3, 4, 2, 2, 2))

        def forward(self, x):
            freq = torch.fft.rfftn(x, dim=(-2, -1))
            out = torch.zeros(x.shape[0], 4, x.shape[-2], x.shape[-1] // 2 + 1, dtype=torch.complex64)
            taps = torch.view_as_complex(self.taps)
            out[:, :, :2, :2] = torch.einsum("biuv,iouv->bouv", freq[:, :, :2, :2], taps)
            out[:, :, -2:, :2] = torch.einsum("biuv,iouv->bouv", freq[:, :, -2:, :2], taps)
            return torch.fft.irfftn(out, dim=(-2, -1), s=x.shape[-2:])

    torch.manual_seed(219)
    check_graph(Filter(), (torch.randn(1, 3, 5, 7, requires_grad=True),), inplace=True)


def test_rfft2_filter_preserves_complex_state_and_untouched_frequencies(tmp_path):
    from openassembler.modelfront.runtime import load_weights, save_weights

    class Filter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.taps = torch.nn.Parameter(torch.randn(3, 3, 2, 2, dtype=torch.complex64))

        def forward(self, x):
            freq = torch.fft.rfft2(x)
            mixed = torch.einsum("biuv,iouv->bouv", freq[:, :, :2, :2], self.taps)
            patch = freq.clone()
            patch[:, :, :2, :2] = mixed
            return torch.fft.irfft2(patch, s=x.shape[-2:])

    torch.manual_seed(143)
    model = Filter().eval()
    x = torch.randn(2, 3, 5, 7)
    plan = optimize_plan(capture_model(model, x, allow_inplace=True))
    prepare(plan)
    spec = next(p for p in plan["parameters"] if p["target"] == "taps")
    assert spec["complex_shape"] == [3, 3, 2, 2] and not spec["requires_grad"]
    save_weights(extract_weights(model, plan), plan, tmp_path)
    weights = load_weights(tmp_path, plan, torch, device="cpu")
    torch.testing.assert_close(torch.view_as_complex(weights[spec["name"]]).reshape(model.taps.shape), model.taps)
    result = CPUReference(plan, weights).forward([x])[plan["outputs"][0]]
    torch.testing.assert_close(result, model(x), atol=3e-6, rtol=3e-5)
    with pytest.raises(ModelGraphError, match="FP32"):
        capture_model(model.train(), x, allow_inplace=True)


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("bias", [False, True])
def test_pointwise_conv3d_through_projection(batch, bias):
    shape = [3, 4, 2, 5]
    if batch is not None:
        shape = [batch, *shape]
    compare(torch.nn.Conv3d(3, 5, 1, bias=bias), (torch.randn(shape),), True, True)


@pytest.mark.parametrize("rank,align", [(2, True), (2, False), (3, True), (3, False)])
@pytest.mark.parametrize("padding", ["zeros", "border"])
def test_grid_sample_inputs_coordinates_and_backward(rank, align, padding):
    class Sample(torch.nn.Module):
        def forward(self, image, grid):
            return torch.nn.functional.grid_sample(image, grid, align_corners=align, padding_mode=padding)

    torch.manual_seed(243)
    image = torch.randn(2, 3, *((5, 4) if rank == 2 else (3, 5, 4)))
    grid = torch.rand(2, *((4, 3) if rank == 2 else (3, 2, 4)), rank) * 3 - 1.5
    grid.reshape(-1, rank)[0] = 1.0
    grid.reshape(-1, rank)[1] = -1.0
    grid.reshape(-1, rank)[2] = grid.reshape(-1, rank)[3]
    if padding == "border" and not align:
        edge = torch.tensor([1.0 - 1.0 / width for width in reversed(image.shape[2:])])
        grid.reshape(-1, rank)[2] = edge
        grid.reshape(-1, rank)[3] = -edge
    check_graph(Sample(), (image.requires_grad_(), grid.requires_grad_()))


def test_voxel_arithmetic_keeps_signed_int64_semantics():
    class Voxel(torch.nn.Module):
        def forward(self, coordinates, indices):
            cell = coordinates.floor()
            hashes = ((cell.long() * 2654435761 ^ indices) % 131072).abs()
            return cell, hashes, indices.abs()

    xyz = torch.tensor([-31.01, -1.25, 0.0, 12.42, 37.93])
    ids = torch.tensor([2**63 - 1, -2**63, -1, 1 << 40, 15])
    model = Voxel().eval()
    plan = capture_model(model, (xyz, ids))
    prepare(plan)
    actual = CPUReference(plan, extract_weights(model, plan)).forward((xyz, ids))
    for name, expected in flatten_outputs(plan, model(xyz, ids)).items():
        assert torch.equal(actual[name], expected)


@pytest.mark.parametrize("axis", [0, -1])
def test_cumprod_reverse_scan_preserves_gradients_at_zero_factors(axis):
    class Product(torch.nn.Module):
        def forward(self, x):
            return torch.cumprod(x, axis)

    sample = torch.tensor([[0., 2., 0., -3.], [-1., 0., 2., 4.], [-2., 3., 4., 0.]], requires_grad=True)
    plan = check_graph(Product(), (sample,))
    assert any(step["kernel"] == "cumprod_backward" for step in plan["backward"]["steps"])


@pytest.mark.parametrize("axis,descending", [(1, False), (-1, True)])
def test_argsort_retains_tie_order_on_padded_fibers(axis, descending):
    class Order(torch.nn.Module):
        def forward(self, scores):
            return scores.argsort(dim=axis, descending=descending, stable=True)

    scores = torch.tensor([[[-2., 1., -2.], [4., 1., 4.], [-2., 5., 4.], [0., -1., 3.], [4., 1., 0.]]])
    model = Order().eval()
    plan = optimize_plan(capture_model(model, scores), reuse_storage=True)
    _, prepared, kernels = prepare(plan)
    passes = [step for step in prepared if step["kernel"] == "argsort_pass"]
    assert len(passes) > 1 and len({step["entry"] for step in passes}) == 1
    assert sum(kernel.op == "argsort_pass" for kernel in kernels.values()) == 1
    got = CPUReference(plan, extract_weights(model, plan)).forward([scores])[plan["outputs"][0]]
    assert torch.equal(got, model(scores))


def test_svd_reconstructs_and_completes_rank_deficient_bases():
    from openassembler.modelfront.kernels import emit_kernel
    from tests.test_model_gather import _emulate

    values = torch.tensor([
        [[1 + 2j, -3j, 2], [2j, 1 - 2j, 3], [2, 1, -1j]],
        [[1 + 1j, -2j, 0], [2 + 2j, -4j, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ], dtype=torch.complex64)
    kernel = emit_kernel("jacobi_svd", [{"shape": [3, 3, 3]}] * 2, {"shape": [3, 39]}, {})
    payload, status = _emulate(kernel, [part.contiguous().numpy().tobytes() for part in (values.real, values.imag)],
                               3 * 39 * 4, status=True)
    assert status == 0
    packed = torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(3, 39)
    u = torch.complex(packed[:, :9], packed[:, 9:18]).reshape(3, 3, 3)
    v = torch.complex(packed[:, 21:30], packed[:, 30:]).reshape(3, 3, 3)
    sigma = packed[:, 18:21]
    identity = torch.eye(3, dtype=values.dtype).expand_as(values)
    torch.testing.assert_close(sigma, torch.linalg.svdvals(values), atol=3e-6, rtol=1e-5)
    torch.testing.assert_close((u * sigma.unsqueeze(-2)) @ v, values, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(u.mH @ u, identity, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(v @ v.mH, identity, atol=3e-6, rtol=1e-5)


def test_svd_capture_is_inference_only_and_preserves_tuple_shapes():
    class Decompose(torch.nn.Module):
        def forward(self, x):
            return torch.linalg.svd(x, full_matrices=False)

    x = torch.complex(torch.eye(3), torch.zeros(3, 3))
    model = Decompose().eval()
    plan = capture_model(model, (x,))
    assert "backward" not in plan
    prepare(plan)
    got = CPUReference(plan, {}).forward((x,))
    expected = flatten_outputs(plan, model(x))
    for name in plan["outputs"]:
        torch.testing.assert_close(got[name], expected[name])
    with pytest.raises(ModelGraphError, match="SVD requires FP32 inference"):
        capture_model(Decompose(), (x.real.contiguous(),))


@pytest.mark.parametrize("aliases", [False, True])
def test_index_accumulations_on_disjoint_fresh_rows(aliases):
    class Rows(torch.nn.Module):
        def forward(self, src, idx):
            output = torch.zeros(src.shape[0], src.shape[1], 5, dtype=src.dtype, device=src.device)
            old_row = output[0] if aliases else None
            for b in range(src.shape[0]):
                output[b].index_add_(1, idx[b], src[b])
            if aliases:
                return output[0] + old_row
            return output

    x = torch.randn(2, 3, 4, requires_grad=True)
    indices = torch.tensor([[0, 2, 2, 4], [1, 0, 1, 1]])
    if aliases:
        with pytest.raises(ModelGraphError):
            capture_model(Rows(), (x, indices), allow_inplace=True)
    else:
        check_graph(Rows(), (x, indices), inplace=True)


def test_integer_row_read_sees_functional_scratch_assignments():
    class AssignThenRead(torch.nn.Module):
        def forward(self, x):
            scratch = torch.zeros((3, 4), dtype=x.dtype, device=x.device)
            scratch[:, :2] = x
            scratch[..., 3] = 1.0
            return scratch[1]

    x = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_()
    check_graph(AssignThenRead(), (x,), inplace=True)


def test_stack_preserves_high_rank_and_axis():
    class Stack(torch.nn.Module):
        def forward(self, a, b):
            return torch.stack([a, b], dim=1)

    x, y = torch.randn(2, 3, 2, 2, 2), torch.randn(2, 3, 2, 2, 2)
    compare(Stack(), (x, y), True, True)


@pytest.mark.parametrize("op", [
    lambda: torch.nn.GroupNorm(2, 4),
    lambda: torch.nn.InstanceNorm3d(4, affine=True),
])
def test_volume_channel_norm(op):
    compare(op(), (torch.randn(2, 4, 3, 2, 5),), True, True)
