"""Whole-ML-Repo Benchmark Suite for OA vs TorchInductor vs Eager PyTorch.

Benchmarks:
1. All 6 existing ``exp/model_perf/whole_stack_source/repos/`` at ``small``,
   ``standard``, and a new ``large`` scale:
   - residual_regression
   - cnn_energy
   - gated_forecaster
   - causal_decoder
   - geometric_attention
   - ragged_recommender
2. All 4 new realistic ML repositories under ``exp/full_ml_benchmark/ml_repos/``
   at ``small``, ``standard``, and ``large`` scales:
   - llama_mini_lm
   - mobilenet_depthwise
   - vit_encoder
   - custom_kernel_hybrid

Measures cold compile time (fresh out-dir / isolated Inductor+Triton caches),
steady-state GPU execution time (us/step), compile + N*step amortization for
N = 1, 10, 100, 1000, numerical correctness vs CPU reference, and kernel breakdowns.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_common as bc  # noqa: E402

WHOLE_STACK_DIR = REPO_ROOT / "exp/model_perf/whole_stack_source"
ML_REPOS_DIR = REPO_ROOT / "exp/full_ml_benchmark/ml_repos"

WHOLE_STACK_CASES = json.loads((WHOLE_STACK_DIR / "suite.json").read_text())["cases"]

WHOLE_STACK_LARGE = {
    "residual_regression": {"batch": 512, "width": 1024, "hidden": 4096},
    "cnn_energy": {"batch": 16, "height": 64, "width": 64, "channels": 64},
    "gated_forecaster": {"batch": 512, "width": 512, "hidden": 1536, "outputs": 64},
    "causal_decoder": {"batch": 8, "length": 256, "width": 512, "heads": 8, "vocab": 8192},
    "ragged_recommender": {"bags": 512, "vocab": 24576, "width": 128, "max_length": 47},
    "geometric_attention": {"points": 1024, "dimensions": 3, "width": 64},
}

NEW_ML_REPO_SCALES = {
    "llama_mini_lm": {
        "small": {"batch": 4, "seq_len": 32, "vocab_size": 512, "dim": 128, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "hidden_dim": 256},
        "standard": {"batch": 4, "seq_len": 64, "vocab_size": 2048, "dim": 256, "n_layers": 4, "n_heads": 8, "n_kv_heads": 2, "hidden_dim": 768},
        "large": {"batch": 8, "seq_len": 128, "vocab_size": 4096, "dim": 512, "n_layers": 4, "n_heads": 8, "n_kv_heads": 4, "hidden_dim": 1408},
    },
    "mobilenet_depthwise": {
        "small": {"batch": 4, "img_size": 32, "base_channels": 16, "in_channels": 3, "num_classes": 10},
        "standard": {"batch": 8, "img_size": 64, "base_channels": 32, "in_channels": 3, "num_classes": 10},
        "large": {"batch": 16, "img_size": 96, "base_channels": 48, "in_channels": 3, "num_classes": 10},
    },
    "vit_encoder": {
        "small": {"batch": 4, "img_size": 32, "patch_size": 8, "in_channels": 3, "num_classes": 10, "embed_dim": 64, "num_heads": 4, "mlp_ratio": 2, "num_layers": 2, "dropout": 0.1},
        "standard": {"batch": 8, "img_size": 64, "patch_size": 8, "in_channels": 3, "num_classes": 10, "embed_dim": 192, "num_heads": 6, "mlp_ratio": 4, "num_layers": 4, "dropout": 0.1},
        "large": {"batch": 16, "img_size": 112, "patch_size": 14, "in_channels": 3, "num_classes": 10, "embed_dim": 384, "num_heads": 6, "mlp_ratio": 4, "num_layers": 6, "dropout": 0.1},
    },
    "custom_kernel_hybrid": {
        "small": {"batch": 32, "in_dim": 32, "hidden_dim": 64, "num_classes": 8},
        "standard": {"batch": 128, "in_dim": 128, "hidden_dim": 256, "num_classes": 32},
        "large": {"batch": 256, "in_dim": 512, "hidden_dim": 1024, "num_classes": 64},
    },
}

ALL_REPO_NAMES = [r["repo"] for r in WHOLE_STACK_CASES] + list(NEW_ML_REPO_SCALES)


def _load_module_isolated(tag: str, path: Path):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


def _whole_stack_workload(repo_name: str, scale: str) -> dict:
    row = next(r for r in WHOLE_STACK_CASES if r["repo"] == repo_name)
    cfg = row[scale] if scale in row else WHOLE_STACK_LARGE[repo_name]
    cfg_full = {**cfg, "repo": repo_name, "scale": scale, "loss": row["loss"], "optimizer": row["optimizer"], "lr": row["lr"]}
    opt_policy = (
        {"name": "adamw", "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01, "_torch_foreach": False}
        if row["optimizer"] == "adamw"
        else {"name": "sgd", "_torch_foreach": False}
    )

    def make_case(seed: int):
        torch.manual_seed(seed)
        mod = _load_module_isolated(f"_ws_{repo_name}", WHOLE_STACK_DIR / "repos" / repo_name / "model.py")
        model = mod.create_model(cfg_full)
        inputs = mod.example_inputs(cfg_full, torch.Generator().manual_seed(seed + 1))
        with torch.no_grad():
            out = model(*inputs)
        g_tgt = torch.Generator().manual_seed(seed + 2)
        if row["loss"] == "cross_entropy":
            target = torch.randint(out.shape[-1], (out.shape[0],), generator=g_tgt, dtype=torch.int64)
        else:
            target = torch.randn(out.shape, generator=g_tgt) * 0.2
        return model, inputs, target

    return {
        "case": repo_name,
        "scale": scale,
        "group": "whole_stack_source",
        "config": cfg,
        "seed": 281126,
        "loss": row["loss"],
        "optimizer": opt_policy,
        "lr": float(row["lr"]),
        "lr_schedule": None,
        "clip_grad_norm": None,
        "dropout": "error",
        "allow_inplace": False,
        "inductor_compile_loss": False,
        "rtol": 2e-4,
        "atol": 2e-5,
        "make_case": make_case,
    }


def _new_repo_workload(repo_name: str, scale: str) -> dict:
    cfg = NEW_ML_REPO_SCALES[repo_name][scale]
    root = ML_REPOS_DIR / repo_name

    if repo_name == "llama_mini_lm":
        def make_case(seed: int):
            torch.manual_seed(seed)
            mod = _load_module_isolated(f"_ml_{repo_name}", root / "model.py")
            mcfg = mod.LlamaConfig(
                vocab_size=cfg["vocab_size"],
                seq_len=cfg["seq_len"],
                dim=cfg["dim"],
                n_layers=cfg["n_layers"],
                n_heads=cfg["n_heads"],
                n_kv_heads=cfg["n_kv_heads"],
                hidden_dim=cfg["hidden_dim"],
            )
            model = mod.LlamaMiniLM(mcfg)
            g_in = torch.Generator().manual_seed(seed + 1)
            g_tgt = torch.Generator().manual_seed(seed + 2)
            tokens = torch.randint(0, cfg["vocab_size"], (cfg["batch"], cfg["seq_len"]), generator=g_in, dtype=torch.int64)
            target = torch.randint(0, cfg["vocab_size"], (cfg["batch"], cfg["seq_len"]), generator=g_tgt, dtype=torch.int64)
            return model, (tokens,), target

        return {
            "case": repo_name,
            "scale": scale,
            "group": "ml_repos",
            "config": cfg,
            "seed": 7,
            "loss": "cross_entropy",
            "optimizer": {"name": "adamw", "beta1": 0.9, "beta2": 0.95, "epsilon": 1e-8, "weight_decay": 0.01, "_torch_foreach": True},
            "lr": 3e-4,
            "lr_schedule": {"name": "cosine", "min_lr": 1e-5, "total_steps": 20},
            "clip_grad_norm": 1.0,
            "dropout": "error",
            "allow_inplace": False,
            "inductor_compile_loss": False,
            "rtol": 2e-4,
            "atol": 2e-5,
            "make_case": make_case,
        }

    if repo_name == "mobilenet_depthwise":
        def make_case(seed: int):
            torch.manual_seed(seed)
            mod = _load_module_isolated(f"_ml_{repo_name}", root / "model.py")
            mcfg = mod.MobileNetConfig(
                in_channels=cfg["in_channels"],
                num_classes=cfg["num_classes"],
                base_channels=cfg["base_channels"],
                img_size=cfg["img_size"],
            )
            model = mod.MobileNetDepthwise(mcfg)
            g_in = torch.Generator().manual_seed(seed + 1)
            g_tgt = torch.Generator().manual_seed(seed + 2)
            images = torch.randn(cfg["batch"], cfg["in_channels"], cfg["img_size"], cfg["img_size"], generator=g_in) * 0.25
            target = torch.randint(0, cfg["num_classes"], (cfg["batch"],), generator=g_tgt, dtype=torch.int64)
            return model, (images,), target

        return {
            "case": repo_name,
            "scale": scale,
            "group": "ml_repos",
            "config": cfg,
            "seed": 11,
            "loss": "cross_entropy",
            "optimizer": {"name": "sgd", "momentum": 0.9, "weight_decay": 1e-4, "_torch_foreach": True},
            "lr": 0.02,
            "lr_schedule": None,
            "clip_grad_norm": None,
            "dropout": "error",
            "allow_inplace": False,
            "inductor_compile_loss": False,
            "rtol": 2e-4,
            "atol": 2e-5,
            "make_case": make_case,
        }

    if repo_name == "vit_encoder":
        def make_case(seed: int):
            torch.manual_seed(seed)
            mod = _load_module_isolated(f"_ml_{repo_name}", root / "model.py")
            mcfg = mod.ViTConfig(
                img_size=cfg["img_size"],
                patch_size=cfg["patch_size"],
                in_channels=cfg["in_channels"],
                num_classes=cfg["num_classes"],
                embed_dim=cfg["embed_dim"],
                num_heads=cfg["num_heads"],
                mlp_ratio=cfg["mlp_ratio"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
            )
            model = mod.ViTEncoder(mcfg)
            g_in = torch.Generator().manual_seed(seed + 1)
            g_tgt = torch.Generator().manual_seed(seed + 2)
            images = torch.randn(cfg["batch"], cfg["in_channels"], cfg["img_size"], cfg["img_size"], generator=g_in) * 0.25
            target = torch.randint(0, cfg["num_classes"], (cfg["batch"],), generator=g_tgt, dtype=torch.int64)
            return model, (images,), target

        return {
            "case": repo_name,
            "scale": scale,
            "group": "ml_repos",
            "config": cfg,
            "seed": 13,
            "loss": "cross_entropy",
            "optimizer": {"name": "adamw", "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01, "_torch_foreach": True},
            "lr": 3e-4,
            "lr_schedule": None,
            "clip_grad_norm": None,
            "dropout": "rng",
            "allow_inplace": False,
            "inductor_compile_loss": False,
            "rtol": 2e-4,
            "atol": 2e-5,
            "make_case": make_case,
        }

    if repo_name == "custom_kernel_hybrid":
        from openassembler.modelfront.frontend import load_config
        from openassembler.modelfront.registry import apply as apply_custom_ops

        toml_cfg = load_config(root)

        def make_case(seed: int):
            torch.manual_seed(seed)
            mod = _load_module_isolated(f"_ml_torch_{repo_name}", root / "model.py")
            mcfg = mod.HybridConfig(in_dim=cfg["in_dim"], hidden_dim=cfg["hidden_dim"], num_classes=cfg["num_classes"])
            model = mod.HybridCustomNet(mcfg)
            g_in = torch.Generator().manual_seed(seed + 1)
            g_tgt = torch.Generator().manual_seed(seed + 2)
            x = torch.randn(cfg["batch"], cfg["in_dim"], generator=g_in) * 0.25
            target = torch.randint(0, cfg["num_classes"], (cfg["batch"],), generator=g_tgt, dtype=torch.int64)
            return model, (x,), target

        def oa_make_case(seed: int):
            torch.manual_seed(seed)
            mod = _load_module_isolated(f"_ml_oa_{repo_name}", root / "model.py")
            if toml_cfg.get("custom_ops"):
                apply_custom_ops(root, toml_cfg["custom_ops"])
            mcfg = mod.HybridConfig(in_dim=cfg["in_dim"], hidden_dim=cfg["hidden_dim"], num_classes=cfg["num_classes"])
            model = mod.HybridCustomNet(mcfg)
            g_in = torch.Generator().manual_seed(seed + 1)
            g_tgt = torch.Generator().manual_seed(seed + 2)
            x = torch.randn(cfg["batch"], cfg["in_dim"], generator=g_in) * 0.25
            target = torch.randint(0, cfg["num_classes"], (cfg["batch"],), generator=g_tgt, dtype=torch.int64)
            return model, (x,), target

        return {
            "case": repo_name,
            "scale": scale,
            "group": "ml_repos",
            "config": cfg,
            "seed": 17,
            "loss": "cross_entropy",
            "optimizer": {"name": "sgd", "momentum": 0.9, "_torch_foreach": True},
            "lr": 0.05,
            "lr_schedule": None,
            "clip_grad_norm": None,
            "dropout": "error",
            "allow_inplace": False,
            "inductor_compile_loss": False,
            "source_root": root,
            "rtol": 2e-4,
            "atol": 2e-5,
            "make_case": make_case,
            "oa_make_case": oa_make_case,
        }

    raise ValueError(f"unknown ml_repo: {repo_name}")


def get_workload(case_id: str, scale: str) -> dict:
    if any(r["repo"] == case_id for r in WHOLE_STACK_CASES):
        return _whole_stack_workload(case_id, scale)
    if case_id in NEW_ML_REPO_SCALES:
        return _new_repo_workload(case_id, scale)
    raise ValueError(f"unknown repo benchmark case: {case_id}")


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark 6 existing whole-stack repos + 4 new ML repos across OA, Inductor, and Eager.")
    p.add_argument("--repos", nargs="*", default=ALL_REPO_NAMES)
    p.add_argument("--scales", nargs="*", default=["small", "standard", "large"])
    p.add_argument("--modes", nargs="*", default=["inference", "training"])
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--warmups", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="Reuse completed entries already present in repos_results.json.")
    p.add_argument("--retry-failed", action="store_true", help="With --resume, re-run entries where any candidate failed.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "exp/full_ml_benchmark/results/repos")
    args = p.parse_args()

    bc.set_math_policy()
    env = bc.gpu_environment()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "repos_results.json"
    out_md = args.out_dir / "repos_summary.md"

    kept = bc.load_resume_map(out_json, resume=args.resume, retry_failed=args.retry_failed)
    reps_by_scale = {
        ("small", "inference"): 10, ("small", "training"): 5,
        ("standard", "inference"): 5, ("standard", "training"): 3,
        ("large", "inference"): 3, ("large", "training"): 2,
    }

    selected_keys: list[tuple[str, str, str]] = []
    for repo_name in args.repos:
        for scale in args.scales:
            for mode in args.modes:
                key = (repo_name, scale, mode)
                selected_keys.append(key)
                if key in kept:
                    rec = kept[key]
                    print(f"[bench_repos] skipped (resume) {repo_name} ({scale}, {mode})", flush=True)
                else:
                    reps = reps_by_scale.get((scale, mode), 3)
                    if repo_name == "ragged_recommender" and scale == "large" and mode == "training":
                        reps = 1
                    spec = get_workload(repo_name, scale)
                    print(f"[bench_repos] running {repo_name} ({scale}, {mode}) ...", flush=True)
                    rec = bc.run_benchmark_case(
                        "bench_repos",
                        repo_name,
                        scale,
                        mode,
                        reps=reps,
                        samples=args.samples,
                        warmups=args.warmups,
                    )
                    rec["group"] = spec["group"]
                    rec["config"] = spec["config"]
                    kept[key] = rec
                    ordered = list(kept.values()) if args.resume else [kept[k] for k in selected_keys]
                    bc.save_suite_outputs(
                        out_json,
                        out_md,
                        "ml_repos",
                        "Whole-ML-Repo Benchmark Results",
                        env,
                        ordered,
                    )
                oa_c = rec["candidates"]["oa"]
                ind_c = rec["candidates"]["inductor"]
                print(
                    f"  -> OA={oa_c.get('status')} "
                    f"(compile={oa_c.get('cold_compile_ms')}ms, gpu={oa_c.get('timing', {}).get('gpu_us', {}).get('median')}us) | "
                    f"Ind={ind_c.get('status')} "
                    f"(compile={ind_c.get('cold_compile_ms')}ms, gpu={ind_c.get('timing', {}).get('gpu_us', {}).get('median')}us)",
                    flush=True,
                )
    ordered = list(kept.values()) if args.resume else [kept[k] for k in selected_keys]
    bc.save_suite_outputs(
        out_json,
        out_md,
        "ml_repos",
        "Whole-ML-Repo Benchmark Results",
        env,
        ordered,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
