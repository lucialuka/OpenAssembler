"""Pure-OA clip_grad_norm kernels/reference and Adam zero-grad verification bound tests."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from openassembler import build
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.optimizer import optimizer_options
from openassembler.modelfront.worker import _adam_zero_grad_step_bound, _check


def test_clip_grad_norm_kernels_emit_and_assemble_sm80():
    from openassembler.ptx.parse import parse_module

    g_spec = {"shape": [16, 8], "dtype": "f32"}
    scalar = {"shape": [], "dtype": "f32"}
    k_sq = emit_kernel("grad_norm_sq", [g_spec], scalar)
    k_coef = emit_kernel("clip_grad_coef", [{"shape": [4], "dtype": "f32"}], scalar, {"max_norm": 1.5})
    k_scale = emit_kernel("clip_grad_scale", [g_spec, scalar], g_spec)

    ptx = (
        ".version 8.7\n.target sm_80\n.address_size 64\n"
        + "\n".join(k.ptx for k in (k_sq, k_coef, k_scale))
    )
    mod = parse_module(ptx)
    assert set(mod.kernels) == {k_sq.name, k_coef.name, k_scale.name}
    for kname, kern in mod.kernels.items():
        code, labels, words, exits, nregs = build.generate(kern, "sm_80", "opt")
        assert build.count_insns(code) > 0
        assert words and exits and 1 <= nregs <= 64

    with pytest.raises(ValueError):
        emit_kernel("clip_grad_coef", [{"shape": [4], "dtype": "f32"}], scalar, {"max_norm": 0.0})
    with pytest.raises(ValueError):
        emit_kernel("clip_grad_coef", [{"shape": [4], "dtype": "f32"}], scalar, {"max_norm": -1.0})
    with pytest.raises(ValueError):
        emit_kernel("clip_grad_coef", [{"shape": [4], "dtype": "f32"}], scalar, {"max_norm": float("nan")})


def test_clip_grad_norm_prepare_and_cpu_reference_parity():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.reference import CPUReference
    from openassembler.modelfront.replay import TrainingReplay

    torch.manual_seed(11)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    x = torch.randn(4, 8)
    plan = capture_model(model, (x,))
    plan["loss"] = "cross_entropy"
    plan["optimizer"] = {"name": "adamw", "weight_decay": 0.01}
    plan["clip_grad_norm"] = 0.25

    _, _, kernels = prepare(plan)
    ops = {k.op for k in kernels.values()}
    assert {"grad_norm_sq", "clip_grad_coef", "clip_grad_scale"} <= ops

    # TrainingReplay must reject clip_grad_norm (requires direct execution).
    plan_sgd = dict(plan)
    plan_sgd["optimizer"] = {"name": "sgd"}
    with pytest.raises(ValueError, match="clip_grad_norm requires direct execution"):
        TrainingReplay(plan_sgd, {}, Path("/nonexistent"), {}, torch.zeros(4, dtype=torch.long))

    ref = CPUReference(plan, extract_weights(model, plan))
    pt_model = copy.deepcopy(model)
    pt_opt = torch.optim.AdamW(pt_model.parameters(), lr=1e-2, weight_decay=0.01, foreach=False)
    inp_name = plan["inputs"][0]["name"]

    for step in range(3):
        inp = torch.randn(4, 8, generator=torch.Generator().manual_seed(100 + step)) * 2.0
        tgt = torch.randint(0, 4, (4,), generator=torch.Generator().manual_seed(200 + step), dtype=torch.long)

        pt_model.zero_grad(set_to_none=True)
        loss_pt = torch.nn.functional.cross_entropy(pt_model(inp), tgt)
        loss_pt.backward()
        raw_norm = torch.nn.utils.clip_grad_norm_(pt_model.parameters(), max_norm=0.25)
        assert float(raw_norm) > 0.25  # ensure clipping actually triggered
        pt_opt.step()

        res = ref.train_step({inp_name: inp}, tgt, lr=1e-2)
        torch.testing.assert_close(res["loss"].reshape(()), loss_pt, rtol=1e-4, atol=1e-5)
        by_target = {p["name"]: p["target"] for p in plan["parameters"]}
        pt_params = dict(pt_model.named_parameters())
        for pname, grad in res["gradients"]["parameters"].items():
            torch.testing.assert_close(grad, pt_params[by_target[pname]].grad, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(ref.weights[pname], pt_params[by_target[pname]].detach(), rtol=1e-4, atol=1e-5)


def test_adam_zero_grad_propagated_bound_passes_noise_and_rejects_bugs():
    torch = pytest.importorskip("torch")
    policy = optimizer_options({"name": "adamw", "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01})
    cfg = {"rtol": 1e-4, "atol": 1e-5}
    rate = 1e-3

    # Element 0: real gradient (~0.1). Element 1: exact zero-grad key-bias FP32 noise (+1e-10 vs -1e-10).
    g_oa = torch.tensor([0.1, 1.0e-10], dtype=torch.float32)
    g_ref = torch.tensor([0.1, -1.0e-10], dtype=torch.float32)
    assert _check(g_oa, g_ref, "0/gradient/p", cfg)["passed"]

    m_oa = (1.0 - policy["beta1"]) * g_oa
    m_ref = (1.0 - policy["beta1"]) * g_ref
    v_oa = (1.0 - policy["beta2"]) * (g_oa * g_oa)
    v_ref = (1.0 - policy["beta2"]) * (g_ref * g_ref)
    assert _check(m_oa, m_ref, "0/optimizer/p/m", cfg)["passed"]
    assert _check(v_oa, v_ref, "0/optimizer/p/v", cfg)["passed"]

    bc1, bc2 = 1.0 - policy["beta1"], 1.0 - policy["beta2"]
    w0 = torch.tensor([1.0, 0.0], dtype=torch.float32)
    w_oa = w0 * (1.0 - rate * policy["weight_decay"]) - rate * (m_oa / bc1) / ((v_oa / bc2).sqrt() + policy["epsilon"])
    w_ref = w0 * (1.0 - rate * policy["weight_decay"]) - rate * (m_ref / bc1) / ((v_ref / bc2).sqrt() + policy["epsilon"])

    # Strict check fails on element 1 due to Adam amplification (~1.98e-5 > 1e-5).
    assert not _check(w_oa, w_ref, "0/parameter/p", cfg)["passed"]

    bound = _adam_zero_grad_step_bound(None, g_oa, g_ref, m_oa, m_ref, v_oa, v_ref, step=1, rate=rate, policy=policy)
    assert float(bound[0]) == 0.0  # real-gradient element receives zero extra slack
    assert float(bound[1]) > 1.5e-5

    # Exact propagated bound passes and flags adam_zero_grad_conditioned.
    chk_ok = _check(w_oa, w_ref, "0/parameter/p", cfg, extra_atol=1.05 * bound)
    assert chk_ok["passed"] is True
    assert chk_ok.get("adam_zero_grad_conditioned") is True

    # A real Adam bug on the real-gradient element MUST still fail.
    w_bug_real = w_oa.clone()
    w_bug_real[0] += 5e-4
    assert _check(w_bug_real, w_ref, "0/parameter/p", cfg, extra_atol=1.05 * bound)["passed"] is False

    # A real Adam bug exceeding the propagated bound on the zero-grad element MUST still fail.
    w_bug_zero = w_oa.clone()
    w_bug_zero[1] += 1e-3
    assert _check(w_bug_zero, w_ref, "0/parameter/p", cfg, extra_atol=1.05 * bound)["passed"] is False

    # Wrong gradient MUST still fail the strict gradient check.
    g_bad = torch.tensor([0.1, 1e-3], dtype=torch.float32)
    assert _check(g_bad, g_ref, "0/gradient/p", cfg)["passed"] is False


def test_dropout_rng_reference_single_step_per_train_iteration():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.reference import CPUReference

    torch.manual_seed(3)
    m = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 4))
    x = torch.randn(4, 8)
    plan = capture_model(m, (x,), dropout="rng", seed=7)
    plan["loss"] = "mse"
    ref = CPUReference(plan, extract_weights(m, plan))
    assert ref._rng_step == 0
    ref.train_step({plan["inputs"][0]["name"]: x}, torch.randn(4, 4), lr=1e-2)
    assert ref._rng_step == 1
