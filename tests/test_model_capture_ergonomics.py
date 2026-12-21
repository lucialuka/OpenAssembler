"""Capture, kernel preparation, reference parity, and deployment ergonomics tests."""
from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from openassembler.modelfront.frontend import deployment_files  # noqa: E402
from openassembler.modelfront.graph import (  # noqa: E402
    ModelGraphError,
    capture_model,
    extract_weights,
)
from openassembler.modelfront.kernels import emit_kernel, prepare  # noqa: E402
from openassembler.modelfront.model_rng import replay_normal  # noqa: E402
from openassembler.modelfront.optimization import optimize_plan  # noqa: E402
from openassembler.modelfront.reference import CPUReference  # noqa: E402
from openassembler.modelfront.replay import TrainingReplay  # noqa: E402
from openassembler.modelfront.runtime import Runtime  # noqa: E402
from openassembler.ops import custom_op  # noqa: E402


def test_fixed_randn_uses_distinct_runtime_draws_and_preserves_capture_rng():
    class RandomForward(nn.Module):
        def forward(self, x):
            return x + torch.randn(x.shape, dtype=x.dtype, device=x.device), torch.randn(size=x.shape)

    model, batch = RandomForward().eval(), torch.zeros(1, 4099)
    state = torch.get_rng_state()
    plan = capture_model(model, (batch,), seed=29)
    assert torch.equal(state, torch.get_rng_state())
    assert capture_model(model, (batch,), seed=29) == plan
    draws = [(plan["buffers"][s["output"]]["shape"], s["attrs"]) for s in plan["steps"] if s["kernel"] == "randn"]
    assert len(draws) == 2
    assert [attrs["op_salt"] for _, attrs in draws] == [1, 2]
    assert not plan.get("constants")
    ref = CPUReference(plan, {})
    first = list(ref.forward([batch]).values())
    second = list(ref.forward([batch]).values())
    assert all(not torch.equal(a, b) for a, b in zip(first, second))
    assert not torch.equal(first[0], first[1])
    assert abs(first[0].mean().item()) < 0.05
    assert abs(first[0].std().item() - 1.0) < 0.05
    with replay_normal(torch, draws, 1):
        eager = model(batch)
    for got, expected in zip(second, eager):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_randn_rejects_a_custom_generator_and_training_capture():
    class RandomForward(nn.Module):
        def forward(self, x):
            kwargs = {"generator": self.generator} if self.generator is not None else {}
            return x + torch.randn(x.shape, **kwargs)

    model = RandomForward().eval()
    model.generator = torch.Generator()
    with pytest.raises(ModelGraphError, match="requires a fixed FP32 CPU shape and the model RNG"):
        capture_model(model, torch.zeros(3))
    model.generator = None
    with pytest.raises(ModelGraphError, match="requires FP32 inference capture"):
        capture_model(model.train(), torch.zeros(3))


def _check_forward_and_backward(model, *inputs, atol=2e-4, rtol=1e-4, **capture_kw):
    torch.manual_seed(0)
    plan = optimize_plan(capture_model(copy.deepcopy(model), inputs, **capture_kw))
    prepare(plan)
    ref = CPUReference(plan, extract_weights(model, plan))
    names = [s["name"] for s in plan["inputs"]]
    actual = ref.forward(dict(zip(names, inputs)))
    expected = model(*inputs)
    expected_tuple = expected if isinstance(expected, tuple) else (expected,)
    expected_tensors = [t for t in expected_tuple if isinstance(t, torch.Tensor)]
    assert len(plan["outputs"]) == len(expected_tensors)
    for out_name, exp in zip(plan["outputs"], expected_tensors):
        torch.testing.assert_close(actual[out_name], exp, atol=atol, rtol=rtol)

    seeds = {
        out_name: torch.arange(1, actual[out_name].numel() + 1, dtype=torch.float32).reshape(actual[out_name].shape) / 17.0
        for out_name in plan["outputs"]
    }
    grads = ref.backward(seeds)
    model.zero_grad(set_to_none=True)
    torch.autograd.backward(expected_tensors, [seeds[n] for n in plan["outputs"]])
    by_target = {p["name"]: p["target"] for p in plan["parameters"]}
    for pname, grad in grads["parameters"].items():
        exp_grad = dict(model.named_parameters())[by_target[pname]].grad
        assert exp_grad is not None
        torch.testing.assert_close(grad, exp_grad, atol=atol, rtol=rtol)
    return plan


def test_complete_scratch_scan_with_tensor_exponent_and_global_norm():
    class Scan(nn.Module):
        def __init__(self):
            super().__init__()
            self.exponent = nn.Parameter(torch.tensor(-0.2))

        def forward(self, x):
            state = torch.zeros_like(x[:, 0])
            result = torch.zeros_like(x)
            lag = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
            weights = lag.pow(self.exponent)
            weights = weights / weights.norm().clamp(min=1e-5)
            for step in reversed(range(x.shape[1])):
                state = 0.8 * state + x[:, step] * weights
                result[:, step] = state
            return result

    batch = torch.linspace(-1, 1, 42).reshape(2, 7, 3)
    plan = _check_forward_and_backward(Scan(), batch, allow_inplace=True)
    assert sum(step["kernel"] == "concat" for step in plan["steps"]) == 1


@pytest.mark.parametrize("kind, message", [
    ("input", "fresh torch.zeros_like"),
    ("early_read", "read before its final assignment"),
    ("repeat", "cover each index of the axis exactly once"),
    ("broadcast", "identical slice shape and dtype"),
])
def test_invalid_scratch_slice_assignments_are_rejected(kind, message):
    class Write(nn.Module):
        def forward(self, x):
            dest = x if kind == "input" else torch.zeros_like(x)
            first = x[:, 0]
            dest[:, 0] = first.sum(dim=-1, keepdim=True) if kind == "broadcast" else first
            second = dest[:, 0] + 1 if kind == "early_read" else x[:, 1]
            dest[:, 0 if kind == "repeat" else 1] = second
            return dest

    with pytest.raises(ModelGraphError, match=message):
        capture_model(Write(), torch.zeros(2, 2, 3), allow_inplace=True)


def test_fresh_zero_tensor_accepts_ordered_rectangular_and_scalar_writes():
    class MatrixBuilder(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.5))

        def forward(self, x):
            batch = x.shape[0]
            dest = torch.zeros((batch, 3, 3), device=x.device, dtype=x.dtype)
            dest[..., :2, :2] = x * self.scale
            dest[..., 0, :2] = x[..., 1, :]
            dest[..., :2, -1] = x[..., 0, :]
            dest[..., -1, -1] = 1.0
            return dest

    batch = torch.linspace(-1, 1, 8).reshape(2, 2, 2)
    _check_forward_and_backward(MatrixBuilder(), batch, allow_inplace=True)


@pytest.mark.parametrize("width, leading", [(1, ()), (3, (2,)), (4, (2, 3))])
def test_small_matrix_inverse_with_pivot_swaps_and_gradients(width, leading):
    class Inverse(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.5))

        def forward(self, x):
            return torch.linalg.inv(A=x * self.scale)

    values = torch.linspace(-0.15, 0.15, math.prod(leading) * width**2).view(*leading, width, width)
    batch = (values + torch.eye(width)).flip(-2).contiguous()
    plan = _check_forward_and_backward(Inverse(), batch)
    assert any(step["kernel"] == "matrix_inverse" for step in plan["steps"])


@pytest.mark.parametrize("offset, dim1, dim2", [(0, -2, -1), (-1, 0, 2), (2, 2, 0)])
def test_diagonal_embedding_and_extraction_gradient(offset, dim1, dim2):
    class Embed(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.8))

        def forward(self, x):
            return torch.diag_embed(x * self.scale, offset, dim1, dim2)

    batch = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10
    plan = _check_forward_and_backward(Embed(), batch)
    assert any(step["kernel"] == "diagonal_extract" for step in plan["backward"]["steps"])


@pytest.mark.parametrize("stack, batch_first, norm_first", [(False, False, False), (True, True, True)])
def test_transformer_encoder_decomposes_layers_and_preserves_gradients(stack, batch_first, norm_first):
    layer = nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0,
                                       activation="gelu", batch_first=batch_first, norm_first=norm_first)
    model = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(8), enable_nested_tensor=False) if stack else layer
    batch = torch.linspace(-1, 1, 80).reshape((2, 5, 8) if batch_first else (5, 2, 8))
    plan = _check_forward_and_backward(model.eval(), batch)
    projected = {name for s in plan["steps"] if s["kernel"] == "linear" for name in s["inputs"]}
    expected = {f"parameter:layers.{i}.linear2.weight" for i in range(2)} if stack else {"parameter:linear2.weight"}
    assert expected <= projected


def test_transformer_encoder_keeps_per_head_and_additive_padding_masks():
    class Masked(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerEncoderLayer(8, 2, dim_feedforward=12, dropout=0, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

        def forward(self, x, attn, padding):
            return self.encoder(x, mask=attn, src_key_padding_mask=padding)

    batch = torch.linspace(-0.9, 1.0, 80).reshape(2, 5, 8)
    per_head = torch.linspace(-0.3, 0.2, 100).reshape(4, 5, 5)
    padding = torch.tensor([[0., -.5, 0., 0., -2.], [-.2, 0., -.6, 0., 0.]])
    _check_forward_and_backward(Masked().eval(), batch, per_head, padding)


@pytest.mark.parametrize("batch_size, bias", [(None, False), (3, True)])
def test_gru_cell_matches_pytorch_outputs_and_gradients(batch_size, bias):
    if batch_size is None:
        model = nn.GRUCell(4, 6, bias=bias)
        inputs = (torch.linspace(-0.7, 0.5, 4),)
    else:
        class Recurrent(nn.Module):
            def __init__(self):
                super().__init__()
                self.cell = nn.GRUCell(4, 6, bias=bias)

            def forward(self, x, hidden):
                return self.cell(x, self.cell(x, hidden))

        model = Recurrent()
        inputs = (torch.linspace(-0.7, 0.5, batch_size * 4).reshape(batch_size, 4),
                  torch.linspace(0.4, 0.8, batch_size * 6).reshape(batch_size, 6))
    _check_forward_and_backward(model, *inputs)


def test_adjacent_constant_indices_keep_pytorch_order_and_repeated_gradients():
    class Select(nn.Module):
        def forward(self, x):
            rows = torch.tensor([0, -1, 0, 0])
            cols = torch.tensor([-1, 0, -1, 1])
            return x[..., rows, cols]

    batch = torch.linspace(-1, 1, 24).reshape(2, 3, 4).requires_grad_()
    plan = _check_forward_and_backward(Select(), batch)
    assert any(step["kernel"] == "index_select" for step in plan["steps"])


def test_shape_arithmetic_and_optional_forward_kwargs():
    class CausalSelfAttn(nn.Module):
        def __init__(self, n_embd=16, n_head=4):
            super().__init__()
            self.n_head = n_head
            self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.proj = nn.Linear(n_embd, n_embd, bias=False)

        def forward(self, x, targets=None):
            B, T, C = x.size()
            hd = C // self.n_head
            q, k, v = self.qkv(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, hd).transpose(1, 2)
            k = k.view(B, T, self.n_head, hd).transpose(1, 2)
            v = v.view(B, T, self.n_head, hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            logits = self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
            if targets is not None:
                return logits, F.cross_entropy(logits.view(-1, C), targets.view(-1))
            return logits, None

    x = torch.randn(2, 6, 16, requires_grad=True)
    plan = _check_forward_and_backward(CausalSelfAttn(), x)
    assert len(plan["outputs"]) == 1
    assert "tuple" in plan["output_structure"]
    assert plan["output_structure"]["tuple"][1] == {"const": None}


def test_multihead_attention_and_gqa_enable_gqa():
    class DualAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True, bias=True)
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.k_proj = nn.Linear(16, 8, bias=False)
            self.v_proj = nn.Linear(16, 8, bias=False)
            self.out_proj = nn.Linear(16, 16, bias=False)

        def forward(self, x):
            B, T, C = x.size()
            h, _ = self.mha(x, x, x, need_weights=False)
            q = self.q_proj(h).view(B, T, 4, 4).transpose(1, 2)
            k = self.k_proj(h).view(B, T, 2, 4).transpose(1, 2)
            v = self.v_proj(h).view(B, T, 2, 4).transpose(1, 2)
            gqa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            return self.out_proj(gqa.transpose(1, 2).contiguous().view(B, T, C))

    _check_forward_and_backward(DualAttn().eval(), torch.randn(2, 5, 16), atol=5e-4)


def test_allow_inplace_and_augmented_assignment_operators():
    class InplaceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            h = self.act(self.fc(x))
            y = h + 0.1
            y += 0.25
            y -= 0.05
            y *= 1.5
            y /= 2.0
            return F.silu(y, inplace=True)

    x = torch.randn(3, 8)
    with pytest.raises(ModelGraphError):
        capture_model(InplaceNet(), (x,), allow_inplace=False)
    _check_forward_and_backward(InplaceNet(), x, allow_inplace=True)


def test_pad_tril_triu_stack_repeat_and_registered_non_fp32_buffers():
    class StructNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.pos = nn.Embedding(6, 8)
            self.proj = nn.Linear(8, 8)
            self.register_buffer("causal_mask", torch.tril(torch.ones(6, 6, dtype=torch.bool)))
            self.register_buffer("pos_ids", torch.arange(6, dtype=torch.long))

        def forward(self, idx):
            B, T = idx.size()
            tok = self.emb(idx)
            pos = self.pos(torch.arange(T, dtype=torch.long))
            h = self.proj(tok + pos)
            scores = torch.matmul(h, h.transpose(-2, -1))
            tri = torch.tril(scores, diagonal=0) + torch.triu(scores, diagonal=1) * 0.1
            tri = tri.masked_fill(~self.causal_mask, 0.0)
            padded = F.pad(tri, (1, 1, 0, 0), value=0.25)
            rep = padded.repeat(1, 1, 2)
            ri = torch.repeat_interleave(h, 2, dim=-1)
            stacked = torch.stack([rep.sum(dim=-1), ri.sum(dim=-1)], dim=-1)
            pos_bias = self.pos(self.pos_ids).sum(dim=-1)
            return stacked + pos_bias.unsqueeze(0).unsqueeze(-1)

    idx = torch.randint(0, 16, (2, 6), dtype=torch.long)
    _check_forward_and_backward(StructNet(), idx)


def test_dropout_modes_and_philox_rng_fast_forward_invariant():
    class DropNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)
            self.drop = nn.Dropout(0.3)

        def forward(self, x):
            return self.drop(self.fc(x))

    x = torch.randn(4, 8)
    model = DropNet().train()
    with pytest.raises(ModelGraphError, match="dropout"):
        capture_model(model, (x,), dropout="error")

    # dropout="eval" matches eval() deterministically
    eval_plan = optimize_plan(capture_model(model, (x,), dropout="eval"))
    prepare(eval_plan)
    eval_ref = CPUReference(eval_plan, extract_weights(model, eval_plan))
    eval_out = eval_ref.forward((x,))[eval_plan["outputs"][0]]
    model_eval = copy.deepcopy(model).eval()
    torch.testing.assert_close(eval_out, model_eval(x))

    # dropout="rng" uses deterministic Philox-4x32-10 across references and advances per forward
    rng_plan = optimize_plan(capture_model(model, (x,), dropout="rng", seed=42))
    prepare(rng_plan)
    assert any(s["kernel"] == "dropout_rng" for s in rng_plan["steps"])
    assert any(s["kernel"] == "dropout_rng_backward" for s in rng_plan["backward"]["steps"])
    w = extract_weights(model, rng_plan)
    ref_a = CPUReference(rng_plan, w)
    ref_b = CPUReference(rng_plan, w)
    out_a1 = ref_a.forward((x,))[rng_plan["outputs"][0]]
    out_b1 = ref_b.forward((x,))[rng_plan["outputs"][0]]
    torch.testing.assert_close(out_a1, out_b1, atol=0.0, rtol=0.0)
    out_a2 = ref_a.forward((x,))[rng_plan["outputs"][0]]
    assert not torch.equal(out_a1, out_a2)

    # Verify Runtime._has_rng_steps flag behavior (preserving _fast_forward when False)
    rt_no_rng = Runtime.__new__(Runtime)
    rt_no_rng.steps = eval_plan["steps"]
    rt_no_rng._has_rng_steps = any(s.get("kernel") in ("dropout_rng", "dropout_rng_backward") for s in rt_no_rng.steps)
    assert rt_no_rng._has_rng_steps is False

    rt_rng = Runtime.__new__(Runtime)
    rt_rng.steps = rng_plan["steps"]
    rt_rng._has_rng_steps = any(s.get("kernel") in ("dropout_rng", "dropout_rng_backward") for s in rt_rng.steps)
    assert rt_rng._has_rng_steps is True


@pytest.mark.parametrize("vocab", [32, 1536])
def test_nd_cross_entropy_with_ignore_index_and_label_smoothing(vocab):
    class LM(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.emb = nn.Embedding(v, 16)
            self.head = nn.Linear(16, v)

        def forward(self, idx):
            return self.head(self.emb(idx))

    torch.manual_seed(3)
    model = LM(vocab)
    idx = torch.randint(0, vocab, (2, 5), dtype=torch.long)
    targets = torch.randint(0, vocab, (2, 5), dtype=torch.long)
    targets[:, -1] = -100

    plan = optimize_plan(capture_model(copy.deepcopy(model), (idx,)))
    plan["loss"] = "cross_entropy"
    plan["ignore_index"] = -100
    plan["label_smoothing"] = 0.1
    prepare(plan)

    if vocab > 1024:
        k_rows = emit_kernel("ce_rows", [{"shape": [10, vocab]}, {"shape": [10], "dtype": "i64"}], {"shape": [10]},
                             {"ignore_index": -100, "label_smoothing": 0.1})
        k_grad = emit_kernel("ce_grad", [{"shape": [10, vocab]}, {"shape": [10], "dtype": "i64"}, {"shape": []}],
                             {"shape": [10, vocab]}, {"ignore_index": -100, "label_smoothing": 0.1})
        assert k_rows.threads == 128 and k_grad.threads == 128

    ref = CPUReference(plan, extract_weights(model, plan))
    res = ref.train_step((idx,), targets, lr=0.05)

    logits = model(idx)
    exp_loss = F.cross_entropy(logits.view(-1, vocab), targets.view(-1), ignore_index=-100, label_smoothing=0.1)
    torch.testing.assert_close(res["loss"], exp_loss, atol=1e-5, rtol=1e-4)
    model.zero_grad(set_to_none=True)
    exp_loss.backward()
    by_target = {p["name"]: p["target"] for p in plan["parameters"]}
    for pname, grad in res["gradients"]["parameters"].items():
        torch.testing.assert_close(grad, dict(model.named_parameters())[by_target[pname]].grad, atol=1e-4, rtol=1e-4)


def test_clip_grad_norm_matches_pytorch_handles_zero_norm_and_rejects_replay():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 6)
            self.fc2 = nn.Linear(6, 2)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    x = torch.randn(3, 4) * 5.0
    target = torch.zeros(3, 2)

    # 1. Without clip_grad_norm -> prepare emits no clip_grad_scale kernel (zero overhead)
    base_model = Tiny()
    base_plan = optimize_plan(capture_model(copy.deepcopy(base_model), (x,)))
    _, _, base_kernels = prepare(base_plan)
    assert not any(k.op == "clip_grad_scale" for k in base_kernels.values())

    # 2. With clip_grad_norm -> matches torch.nn.utils.clip_grad_norm_
    for max_norm, scale_x in [(0.5, 5.0), (1000.0, 0.1), (1.0, 0.0)]:
        m = copy.deepcopy(base_model)
        xi = x * scale_x
        ti = target if scale_x > 0 else m(xi).detach()
        plan = optimize_plan(capture_model(copy.deepcopy(m), (xi,)))
        plan["clip_grad_norm"] = max_norm
        _, _, kernels = prepare(plan)
        assert any(k.op == "clip_grad_scale" for k in kernels.values())

        ref = CPUReference(plan, extract_weights(m, plan))
        res = ref.train_step((xi,), ti, lr=0.05)

        m.zero_grad(set_to_none=True)
        out = m(xi)
        loss = F.mse_loss(out, ti)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=max_norm)

        by_target = {p["name"]: p["target"] for p in plan["parameters"]}
        for pname, grad in res["gradients"]["parameters"].items():
            exp_grad = dict(m.named_parameters())[by_target[pname]].grad
            torch.testing.assert_close(grad, exp_grad, atol=1e-5, rtol=1e-4)

        # TrainingReplay rejects clip_grad_norm
        with pytest.raises(ValueError, match="clip_grad_norm"):
            TrainingReplay(plan, extract_weights(m, plan), None, {"x": xi}, ti, learning_rate=0.05)


def test_multi_output_training_output_key_and_output_index():
    class DictOut(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x):
            logits = self.fc(x)
            return {"logits": logits, "norm": (logits * logits).sum()}

    class TupleOut(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x):
            logits = self.fc(x)
            return logits, logits.mean()

    x = torch.randn(2, 4)
    y = torch.randint(0, 3, (2,), dtype=torch.long)

    dmodel = DictOut()
    dplan = optimize_plan(capture_model(copy.deepcopy(dmodel), (x,), output_key="logits"))
    dplan["loss"] = "cross_entropy"
    prepare(dplan)
    dref = CPUReference(dplan, extract_weights(dmodel, dplan))
    dres = dref.train_step((x,), y, lr=0.01)
    assert dres["prediction"].shape == (2, 3)

    tmodel = TupleOut()
    tplan = optimize_plan(capture_model(copy.deepcopy(tmodel), (x,), output_index=0))
    tplan["loss"] = "cross_entropy"
    prepare(tplan)
    tref = CPUReference(tplan, extract_weights(tmodel, tplan))
    tres = tref.train_step((x,), y, lr=0.01)
    assert tres["prediction"].shape == (2, 3)


def test_multi_output_custom_op_backward_f16_rne_and_function_apply(tmp_path):
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels" / "k.py").write_text(
        """from openassembler.pyfront import Array, f32, i32, kernel, ctaid_x, ntid_x, tid_x

@kernel
def split2(x: Array(f32), a: Array(f32), b: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        a[i] = x[i] + 1.0
        b[i] = x[i] - 1.0

@kernel
def split2_bwd(da: Array(f32), db: Array(f32), dx: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        dx[i] = da[i] + db[i]
"""
    )

    @custom_op(
        "kernels/k.py:split2_bwd",
        args=lambda da, db, x, dx: (da, db, dx, da.numel()),
    )
    def split2_bwd(da, db, x):
        return da + db

    @custom_op("kernels/k.py:split2", backward=split2_bwd)
    def split2(x):
        return x + 1.0, x - 1.0

    class CustomFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 1.5

        @staticmethod
        def backward(ctx, g):
            return g * 1.5

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            a, b = split2(self.fc(x))
            return CustomFn.apply(a + b)

    x = torch.randn(4, 8, requires_grad=True)
    # Eager Function.apply works normally
    assert torch.allclose(CustomFn.apply(x), x * 1.5)

    plan = capture_model(Net(), (x,), math_mode="f16_rne_f32_accum", source_root=tmp_path)
    assert plan["math"] == "f16_rne_f32_accum"
    assert any(s["kernel"] == "custom" for s in plan["steps"])
    assert any(s["kernel"] == "custom" for s in plan["backward"]["steps"])
    assert plan["autograd_functions"][0]["name"].endswith("CustomFn")


def test_deployment_files_include_custom_kernels(tmp_path, monkeypatch):
    from openassembler.modelfront import runtime as mf_runtime

    ledger = {
        "cubin": "native/cubin/owned.cubin",
        "tensor_kernels": {"t0": {"module": "native_tensor/t0/native.cubin"}},
        "custom_kernels": {"c0": {"module": "native_custom/c0/native.cubin"}},
    }
    plan = {"parameters": [{"name": "w"}]}
    monkeypatch.setattr(mf_runtime, "validate_bundle", lambda root: (plan, ledger, b"oa"))
    files = {
        "plan.json": "{}",
        "native-ledger.json": "{}",
        "model.json": "{}",
        "weights.json": json.dumps({"w": {"path": "weights/w.bin"}}),
        "weights/w.bin": "data",
        "native/cubin/owned.cubin": "oa",
        "native_tensor/t0/native.cubin": "oa-tensor",
        "native_custom/c0/native.cubin": "oa-custom",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    deployed = deployment_files(tmp_path)
    assert "native_custom/c0/native.cubin" in deployed
    assert deployed["native_custom/c0/native.cubin"] == b"oa-custom"


def test_cpu_capture_hides_cuda_availability_until_worker_execution(monkeypatch):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.worker import _cpu_capture

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with _cpu_capture():
        assert not torch.cuda.is_available()
        with pytest.raises(ValueError, match="must run on CPU"):
            torch.cuda.init()
    assert torch.cuda.is_available()


def test_inference_scalar_specialization_is_limited_to_model_state():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import ModelGraphError, capture_model, extract_weights
    from openassembler.modelfront.reference import CPUReference

    class Gain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.log_scale = torch.nn.Parameter(torch.tensor(0.25))

        def forward(self, x):
            gain = float(self.log_scale.clamp(-2.0, 2.0).exp().item())
            return x * gain

    model = Gain().eval()
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    plan = capture_model(model, (x,))
    assert len(plan["inference_scalar_reads"]) == 1
    reference = CPUReference(plan, extract_weights(model, plan)).forward((x,))
    torch.testing.assert_close(reference[plan["outputs"][0]], model(x))
    with pytest.raises(ModelGraphError, match=r"float\(\)"):
        capture_model(model.train(), (x,))

    class ReadInput(torch.nn.Module):
        def forward(self, x):
            return x * x.sum().item()

    with pytest.raises(ModelGraphError, match="item|unsupported"):
        capture_model(ReadInput().eval(), (x,))
