"""Method 1: Local ML/RL candidate synthesizer and calibrated linear policy.

Pure stdlib implementation (zero external ML/network dependencies).
Synthesizes candidate ``[model]`` contracts strictly from AST/config evidence
in ``discovery_context.build_repo_context`` and scores them via a calibrated
sigmoid policy loaded from ``discovery_policy.json`` with abstention support.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

FEATURE_NAMES: tuple[str, ...] = (
    "is_factory",
    "is_top_level_module",
    "observed_call_site",
    "has_example_inputs",
    "has_train_loop_evidence",
    "has_config_file_evidence",
    "layer_dim_consistent",
    "dtype_inference_consistent",
    "multi_input_complete",
    "has_custom_op_match",
    "training_contract_present",
    "entrypoint_hint_match",
    "shapes_hint_match",
    "unique_top_level_model",
    "competing_independent_models",
    "missing_shape_evidence",
    "has_unsupported_while",
    "non_composed_ratio",
    "symbol_reference_count",
    "shape_evidence_strength",
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "is_factory": 1.20,
    "is_top_level_module": 1.10,
    "observed_call_site": 1.45,
    "has_example_inputs": 1.35,
    "has_train_loop_evidence": 0.45,
    "has_config_file_evidence": 1.00,
    "layer_dim_consistent": 1.25,
    "dtype_inference_consistent": 0.95,
    "multi_input_complete": 1.35,
    "has_custom_op_match": 0.45,
    "training_contract_present": 0.35,
    "entrypoint_hint_match": 1.80,
    "shapes_hint_match": 1.60,
    "unique_top_level_model": 1.10,
    "competing_independent_models": -4.20,
    "missing_shape_evidence": -8.50,
    "has_unsupported_while": -8.50,
    "non_composed_ratio": 0.55,
    "symbol_reference_count": 0.55,
    "shape_evidence_strength": 1.45,
}
DEFAULT_BIAS: float = -4.50
DEFAULT_ABSTENTION_THRESHOLD: float = 0.65
DEFAULT_MARGIN_THRESHOLD: float = 0.12

_BATCH_KEYS = ("batch_size", "batch", "rows", "bs", "micro_batch_size", "b")
_SEQ_KEYS = ("seq_len", "seq", "sequence_length", "length", "block_size", "context_length", "max_seq_len", "max_len", "t")
_CHANNEL_KEYS = ("in_channels", "input_channels", "channels", "c")
_IMG_SIZE_KEYS = ("img_size", "image_size", "size", "resolution")
_HEIGHT_KEYS = ("height", "img_h", "image_h", "h")
_WIDTH_KEYS = ("width", "img_w", "image_w", "w")
_FEAT_KEYS = ("in_features", "input_dim", "in_dim", "features", "d_in", "feature_dim")
_VOCAB_KEYS = ("vocab_size", "vocab", "n_vocab")
_PREFERRED_OUTPUT_KEYS = ("logits", "output", "out", "pred", "preds", "prediction", "y_hat")


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _pos_int(v) -> int | None:
    if type(v) is int and 0 < v <= 2**24:
        return v
    return None


def _valid_shapes_list(val) -> list[list[int]] | None:
    if not isinstance(val, (list, tuple)) or not val:
        return None
    if all(type(d) is int and d > 0 for d in val):
        return [[int(d) for d in val]]
    out: list[list[int]] = []
    for item in val:
        if not isinstance(item, (list, tuple)) or not item or any(type(d) is not int or d <= 0 for d in item):
            return None
        out.append([int(d) for d in item])
    return out


def _registry_key(factory, call):
    parameter = factory.get("registry_parameter")
    if parameter is None:
        return None
    args, kwargs = call.get("factory_args", []), call.get("factory_kwargs", {})
    position = factory["params"].index(parameter)
    return kwargs.get(parameter, args[position] if position < len(args) else factory["defaults"].get(parameter))


def _matches_observed_call(model, call):
    inputs = call["inputs"]
    shapes, dtypes = [arg["shape"] for arg in inputs], [arg["dtype"] for arg in inputs]
    return (call.get("constructor_resolved") and (call["target_file"], call["target"]) == (model["entrypoint"], model["factory"])
            and all(model.get(key, empty) == call.get(key, empty) for key, empty in (
                ("factory_args", []), ("factory_kwargs", {}), ("factory_config", None)))
            and shapes == model["input_shapes"] and dtypes == model.get("input_dtypes", ["f32"] * len(shapes))
            and ("i64" not in dtypes or model.get("input_ranges") == [arg["range"] for arg in inputs]))


def _collect_dim_pool(
    mod: dict | None,
    symbols: dict,
) -> tuple[dict[str, int], bool]:
    """Collect grounded integer dimension hints from constants, dataclasses, config files, and argparse."""
    raw: dict[str, int] = {}
    used_config_file = False

    def _absorb(mapping: dict | None, *, overwrite: bool = False) -> None:
        if not isinstance(mapping, dict):
            return
        for k, v in mapping.items():
            if not isinstance(k, str):
                continue
            iv = _pos_int(v)
            if iv is not None:
                lk = k.lower()
                if overwrite or lk not in raw:
                    raw[lk] = iv

    # 1. Constants from the module's own file (highest priority for local constants)
    constants = symbols.get("constants", {})
    if mod and mod.get("file") in constants:
        _absorb(constants[mod["file"]], overwrite=True)

    # 2. Dataclass defaults for module's config class or single repo config dataclass
    dcs = symbols.get("dataclasses", [])
    if mod and mod.get("init_config_cls"):
        for dc in dcs:
            if dc["name"] == mod["init_config_cls"]:
                _absorb(dc.get("fields"), overwrite=False)
    elif len(dcs) == 1:
        _absorb(dcs[0].get("fields"), overwrite=False)

    # 3. Module __init__ defaults
    if mod:
        _absorb(mod.get("init_defaults"), overwrite=False)

    # 4. Config files (.json/.yaml/.toml)
    for cfg in symbols.get("config_files", []):
        hp = cfg.get("hparams") or {}
        before = len(raw)
        _absorb(hp, overwrite=False)
        if len(raw) > before or any(k in hp for k in ("batch_size", "seq_len", "img_size", "in_features", "in_channels", "vocab_size", "input_shapes", "model_name")):
            used_config_file = True

    # 5. Argparse defaults
    signals = symbols.get("training_signals", {})
    _absorb(signals.get("argparse_defaults"), overwrite=False)

    # 6. Remaining Python file constants (e.g. config.py / train.py)
    for rel, const_map in constants.items():
        if not mod or rel != mod.get("file"):
            _absorb(const_map, overwrite=False)

    def _pick(keys: tuple[str, ...]) -> int | None:
        for k in keys:
            if k in raw:
                return raw[k]
        return None

    dims: dict[str, int] = {}
    for slot, keys in (
        ("batch", _BATCH_KEYS),
        ("seq", _SEQ_KEYS),
        ("channels", _CHANNEL_KEYS),
        ("img_size", _IMG_SIZE_KEYS),
        ("height", _HEIGHT_KEYS),
        ("width", _WIDTH_KEYS),
        ("in_features", _FEAT_KEYS),
        ("vocab", _VOCAB_KEYS),
    ):
        val = _pick(keys)
        if val is not None:
            dims[slot] = val
    return dims, used_config_file


def _infer_shapes_from_module_and_dims(
    mod: dict,
    dims: dict[str, int],
    symbols: dict,
    used_config_file: bool,
) -> tuple[list[list[int]], list[str], list[list[int]], float, list[str]]:
    """Infer grounded input shapes/dtypes/ranges from module structure + dim pool (never hallucinating)."""
    evidence: list[str] = []
    # Check if a config file explicitly declares input_shapes
    for cfg in symbols.get("config_files", []):
        hp = cfg.get("hparams") or {}
        if "input_shapes" in hp:
            parsed = _valid_shapes_list(hp["input_shapes"])
            if parsed:
                dtypes = ["f32"] * len(parsed)
                if isinstance(hp.get("input_dtypes"), list) and len(hp["input_dtypes"]) == len(parsed):
                    if all(d in ("f32", "i64", "bool") for d in hp["input_dtypes"]):
                        dtypes = list(hp["input_dtypes"])
                ranges = _build_ranges(dtypes, mod, dims)
                evidence.append(f"config_input_shapes:{cfg['file']}")
                return parsed, dtypes, ranges, 0.85, evidence

    fwd_args = list(mod.get("forward_args", []))
    fwd_defaults = mod.get("forward_defaults", {})
    req_args = [a for a in fwd_args if a not in fwd_defaults]
    if not req_args and fwd_args:
        req_args = [fwd_args[0]]
    if not req_args:
        return [], [], [], 0.0, evidence

    arg_layers = mod.get("arg_layers", {})
    input_layers = mod.get("input_layers", [])
    layers_by_attr = mod.get("layers_by_attr", {})
    int_args = set(mod.get("int_args", []))
    mask_args = set(mod.get("mask_args", []))
    mask_hints = mod.get("mask_hints", {})
    reshape_dims = mod.get("reshape_dims", [])
    param_shapes = mod.get("param_shapes", {})

    batch = dims.get("batch")
    seq = dims.get("seq")
    # Also check positive reshape_dims or param_shapes for seq/batch if missing
    if seq is None:
        for pname, pshape in param_shapes.items():
            if any(k in pname.lower() for k in ("pos", "seq")) and len(pshape) >= 2:
                seq = pshape[0]
                break
    if batch is None:
        for rshape in reshape_dims:
            if len(rshape) >= 2 and rshape[0] > 0:
                batch = rshape[0]
                evidence.append("batch_from_reshape")
                break

    shapes: list[list[int]] = []
    dtypes: list[str] = []
    ranges: list[list[int]] = []
    inferred_primary: list[int] | None = None

    for idx, arg_name in enumerate(req_args):
        layers_for_arg = arg_layers.get(arg_name) or ([input_layers[0]] if idx == 0 and input_layers else [])
        first_layer = layers_for_arg[0] if layers_for_arg else None
        kind = first_layer.get("kind") if first_layer else None

        if arg_name in int_args or kind == "embedding":
            vocab = (first_layer.get("vocab_size") if first_layer else None) or dims.get("vocab")
            if batch is not None and seq is not None and vocab is not None:
                s = [batch, seq]
                shapes.append(s)
                dtypes.append("i64")
                ranges.append([0, vocab])
                inferred_primary = inferred_primary or s
                evidence.append(f"inferred_embedding:{arg_name}:{s}")
            else:
                return [], [], [], 0.0, []
            continue

        if arg_name in mask_args:
            mshape: list[int] | None = None
            mh = mask_hints.get(arg_name, {})
            last_r = mh.get("last_reshape")
            if isinstance(last_r, list) and all(type(d) is int and d > 0 for d in last_r):
                mshape = list(last_r)
                rec_attr = mh.get("receiver_attr")
                if rec_attr and rec_attr in layers_by_attr:
                    rl = layers_by_attr[rec_attr][0]
                    if rl.get("kind") == "linear" and rl.get("out_dim") and rl.get("in_dim") == mshape[-1]:
                        mshape[-1] = rl["out_dim"]
            if mshape is None and inferred_primary is not None:
                # Propagate shape from primary input if mask acts on same batch/seq
                if len(inferred_primary) == 2 and dtypes and dtypes[0] == "i64":
                    mshape = list(inferred_primary)
                elif len(inferred_primary) == 3 and batch is not None and seq is not None:
                    ch = dims.get("channels") or inferred_primary[1]
                    mshape = [batch, ch, seq]
                else:
                    mshape = list(inferred_primary)
            if mshape is None:
                return [], [], [], 0.0, []
            shapes.append(mshape)
            dtypes.append("bool")
            ranges.append([0, 2])
            evidence.append(f"inferred_mask:{arg_name}:{mshape}")
            continue

        # Float tensor input
        s_in: list[int] | None = None
        if kind == "conv2d":
            in_c = first_layer.get("in_dim") or dims.get("channels")
            h = dims.get("height") or dims.get("img_size")
            w = dims.get("width") or dims.get("img_size")
            if batch is not None and in_c is not None and h is not None and w is not None:
                s_in = [batch, in_c, h, w]
                evidence.append(f"inferred_conv2d:{arg_name}:{s_in}")
        elif kind == "conv1d":
            in_c = first_layer.get("in_dim") or dims.get("channels")
            if batch is not None and in_c is not None and seq is not None:
                s_in = [batch, in_c, seq]
                evidence.append(f"inferred_conv1d:{arg_name}:{s_in}")
        elif kind in ("linear", "layernorm", "rmsnorm", "mha", "rnn"):
            in_f = first_layer.get("in_dim") or dims.get("in_features")
            if batch is not None and in_f is not None:
                if kind in ("mha", "rnn") and seq is not None:
                    s_in = [batch, seq, in_f]
                elif seq is not None and any(len(r) >= 3 and r[0] == batch and r[1] == seq for r in reshape_dims):
                    s_in = [batch, seq, in_f]
                else:
                    s_in = [batch, in_f]
                evidence.append(f"inferred_{kind}:{arg_name}:{s_in}")
        elif batch is not None and dims.get("in_features") is not None:
            s_in = [batch, dims["in_features"]]
            evidence.append(f"inferred_dims:{arg_name}:{s_in}")

        if s_in is None:
            return [], [], [], 0.0, []
        shapes.append(s_in)
        dtypes.append("f32")
        ranges.append([0, 1])
        inferred_primary = inferred_primary or s_in

    strength = 0.78 if used_config_file else 0.70
    return shapes, dtypes, ranges, strength, evidence


def _build_ranges(dtypes: list[str], mod: dict | None, dims: dict[str, int]) -> list[list[int]]:
    vocab = dims.get("vocab")
    if vocab is None and mod:
        for layer in mod.get("input_layers", []):
            if layer.get("kind") == "embedding" and layer.get("vocab_size"):
                vocab = layer["vocab_size"]
                break
    ranges: list[list[int]] = []
    for dt in dtypes:
        if dt == "i64":
            ranges.append([0, vocab if (type(vocab) is int and vocab > 1) else 64])
        elif dt == "bool":
            ranges.append([0, 2])
        else:
            ranges.append([0, 1])
    return ranges


def _module_tree_flags(mod: dict | None, modules_by_name: dict[str, dict]) -> dict:
    """Aggregate flags from a module and all of its composed child modules."""
    out = {
        "has_dropout": False,
        "has_inplace": False,
        "uses_autograd_fn": [],
        "has_fp64_init": False,
        "has_while_loop": False,
        "called_helpers": [],
    }
    if mod is None:
        return out
    seen: set[str] = set()
    stack = [mod]
    while stack:
        cur = stack.pop()
        name = cur.get("name", "")
        if name in seen:
            continue
        seen.add(name)
        if cur.get("has_dropout"):
            out["has_dropout"] = True
        if cur.get("has_inplace"):
            out["has_inplace"] = True
        if cur.get("has_fp64_init"):
            out["has_fp64_init"] = True
        if cur.get("has_while_loop"):
            out["has_while_loop"] = True
        for af in cur.get("uses_autograd_fn", []):
            if af not in out["uses_autograd_fn"]:
                out["uses_autograd_fn"].append(af)
        for ch in cur.get("called_helpers", []):
            if ch not in out["called_helpers"]:
                out["called_helpers"].append(ch)
        for child_name in cur.get("composed_children", []):
            child = modules_by_name.get(child_name)
            if child is not None:
                stack.append(child)
    return out


def _check_consistency(mod: dict | None, shapes: list[list[int]], dtypes: list[str]) -> tuple[float, float, float]:
    """Return (layer_dim_consistent, dtype_inference_consistent, multi_input_complete)."""
    if not shapes:
        return 0.0, 0.0, 0.0
    if mod is None:
        return 0.5, 0.5, 1.0

    fwd_args = list(mod.get("forward_args", []))
    fwd_defaults = mod.get("forward_defaults", {})
    req_args = [a for a in fwd_args if a not in fwd_defaults]
    if not req_args and fwd_args:
        req_args = [fwd_args[0]]

    if req_args and len(shapes) < len(req_args):
        multi_ok = 0.0
    elif fwd_args and len(shapes) > len(fwd_args):
        multi_ok = 0.0
    else:
        multi_ok = 1.0

    # Check dtype consistency against int_args / mask_args
    int_args = set(mod.get("int_args", []))
    mask_args = set(mod.get("mask_args", []))
    dtype_ok = 1.0
    for idx, arg_name in enumerate(fwd_args[: len(dtypes)]):
        dt = dtypes[idx]
        if arg_name in int_args and dt != "i64":
            dtype_ok = 0.0
        if arg_name in mask_args and dt != "bool":
            dtype_ok = 0.0

    # Check layer dimension consistency
    arg_layers = mod.get("arg_layers", {})
    input_layers = mod.get("input_layers", [])
    checked = 0
    matched = 0
    for idx, shape in enumerate(shapes):
        arg_name = fwd_args[idx] if idx < len(fwd_args) else None
        layers = arg_layers.get(arg_name, []) if arg_name else []
        if not layers and idx == 0 and input_layers:
            layers = [input_layers[0]]
        if not layers:
            continue
        layer = layers[0]
        kind = layer.get("kind")
        in_dim = layer.get("in_dim")
        if kind == "linear" and in_dim is not None:
            checked += 1
            if shape[-1] == in_dim:
                matched += 1
        elif kind == "conv1d" and in_dim is not None:
            checked += 1
            if len(shape) == 3 and shape[1] == in_dim:
                matched += 1
        elif kind == "conv2d" and in_dim is not None:
            checked += 1
            if len(shape) == 4 and shape[1] == in_dim:
                matched += 1
        elif kind == "embedding":
            checked += 1
            if 1 <= len(shape) <= 3 and dtypes[idx] == "i64":
                matched += 1

    if checked == 0:
        layer_ok = 0.5
    else:
        layer_ok = matched / checked
    return float(layer_ok), float(dtype_ok), float(multi_ok)


def _format_lr_schedule(schedules: list[dict], config_hparams: dict) -> dict | None:
    if schedules:
        # Combine LinearLR warmup + CosineAnnealingLR if both appear
        linear_s = next((s for s in schedules if s.get("type") == "linear"), None)
        cosine_s = next((s for s in schedules if s.get("type") == "cosine"), None)
        if cosine_s:
            out: dict = {"name": "cosine"}
            if linear_s and type(linear_s.get("total_iters")) is int and linear_s["total_iters"] >= 0:
                out["warmup_steps"] = linear_s["total_iters"]
            if type(cosine_s.get("T_max")) is int and cosine_s["T_max"] > 0:
                out["total_steps"] = cosine_s["T_max"] + out.get("warmup_steps", 0)
            elif type(cosine_s.get("total_steps")) is int and cosine_s["total_steps"] > 0:
                out["total_steps"] = cosine_s["total_steps"]
            if type(cosine_s.get("eta_min")) in (int, float) and float(cosine_s["eta_min"]) >= 0.0:
                out["min_lr"] = float(cosine_s["eta_min"])
            return out
        first = schedules[0]
        sname = first.get("type")
        if sname in ("constant", "linear", "cosine", "step"):
            out = {"name": sname}
            if type(first.get("total_iters")) is int and first["total_iters"] > 0:
                out["total_steps"] = first["total_iters"]
            if type(first.get("step_size")) is int and first["step_size"] > 0:
                out["step_size"] = first["step_size"]
            if type(first.get("gamma")) in (int, float) and float(first["gamma"]) >= 0.0:
                out["gamma"] = float(first["gamma"])
            return out
    cfg_sched = config_hparams.get("lr_schedule")
    if isinstance(cfg_sched, str) and cfg_sched.lower() in ("constant", "linear", "cosine", "step"):
        return {"name": cfg_sched.lower()}
    if isinstance(cfg_sched, dict) and cfg_sched.get("name") in ("constant", "linear", "cosine", "step"):
        allowed = {"name", "warmup_steps", "total_steps", "min_lr", "gamma", "step_size"}
        return {k: v for k, v in cfg_sched.items() if k in allowed and v is not None}
    return None


def _synthesize_training_and_policy_fields(
    model_cfg: dict,
    mod: dict | None,
    factory_info: dict | None,
    tree_flags: dict,
    signals: dict,
    config_hparams: dict,
    matched_custom_ops: list[dict],
    target_names: set[str],
) -> tuple[bool, bool, list[str]]:
    """Populate training/policy/output/custom_ops fields into ``model_cfg`` in-place.

    Returns ``(has_train_loop_evidence, training_contract_present, evidence_notes)``.
    """
    evidence: list[str] = []
    losses = signals.get("losses", [])
    optimizers = signals.get("optimizers", [])
    schedules = signals.get("lr_schedules", [])
    has_backward = bool(signals.get("has_backward_call"))

    has_train_loop = bool(losses or optimizers or has_backward or config_hparams.get("mode") == "training")
    mode = "training" if has_train_loop else "inference"
    model_cfg["mode"] = mode

    # Loss (only mse or cross_entropy are valid OpenAssembler native losses)
    chosen_loss: str | None = None
    ignore_index = None
    label_smoothing = None
    for loss_item in losses:
        lname = loss_item.get("name")
        if lname in ("mse", "cross_entropy"):
            chosen_loss = lname
            if type(loss_item.get("ignore_index")) is int:
                ignore_index = loss_item["ignore_index"]
            if type(loss_item.get("label_smoothing")) in (int, float) and 0.0 <= float(loss_item["label_smoothing"]) < 1.0:
                label_smoothing = float(loss_item["label_smoothing"])
            evidence.append(f"loss:{lname}")
            break
    if chosen_loss is None and isinstance(config_hparams.get("loss"), str):
        cl = config_hparams["loss"].lower()
        if cl in ("mse", "cross_entropy"):
            chosen_loss = cl
            evidence.append(f"config_loss:{cl}")
    if ignore_index is None and type(config_hparams.get("ignore_index")) is int:
        ignore_index = config_hparams["ignore_index"]
    if label_smoothing is None and type(config_hparams.get("label_smoothing")) in (int, float):
        ls = float(config_hparams["label_smoothing"])
        if 0.0 <= ls < 1.0:
            label_smoothing = ls

    if mode == "training":
        model_cfg["loss"] = chosen_loss or "mse"
        if ignore_index is not None and model_cfg["loss"] == "cross_entropy":
            model_cfg["ignore_index"] = ignore_index
        if label_smoothing is not None and label_smoothing > 0.0 and model_cfg["loss"] == "cross_entropy":
            model_cfg["label_smoothing"] = label_smoothing

    # Optimizer & LR
    opt_name: str | None = None
    opt_src = optimizers[0] if optimizers else None
    if opt_src and opt_src.get("name") in ("sgd", "adam", "adamw"):
        opt_name = opt_src["name"]
        evidence.append(f"optimizer:{opt_name}")
    elif isinstance(config_hparams.get("optimizer"), str):
        co = config_hparams["optimizer"].lower()
        if co in ("sgd", "adam", "adamw"):
            opt_name = co
            evidence.append(f"config_optimizer:{co}")

    if mode == "training" and opt_name:
        model_cfg["optimizer"] = opt_name
        lr = (opt_src.get("lr") if opt_src else None) or config_hparams.get("learning_rate")
        if type(lr) in (int, float) and math.isfinite(float(lr)) and float(lr) > 0:
            model_cfg["learning_rate"] = float(lr)
        wd = (opt_src.get("weight_decay") if opt_src else None)
        if wd is None:
            wd = config_hparams.get("weight_decay")
        if type(wd) in (int, float) and math.isfinite(float(wd)) and float(wd) >= 0.0:
            model_cfg["weight_decay"] = float(wd)
        if opt_name == "sgd":
            mom = (opt_src.get("momentum") if opt_src else None)
            if mom is None:
                mom = config_hparams.get("momentum")
            if type(mom) in (int, float) and math.isfinite(float(mom)) and float(mom) >= 0.0:
                model_cfg["momentum"] = float(mom)
            if opt_src and type(opt_src.get("nesterov")) is bool:
                model_cfg["nesterov"] = opt_src["nesterov"]
            if opt_src and type(opt_src.get("dampening")) in (int, float):
                model_cfg["dampening"] = float(opt_src["dampening"])
        else:
            b1 = (opt_src.get("beta1") if opt_src else None) or config_hparams.get("beta1")
            b2 = (opt_src.get("beta2") if opt_src else None) or config_hparams.get("beta2")
            if (b1 is None or b2 is None) and isinstance(config_hparams.get("betas"), (list, tuple)) and len(config_hparams["betas"]) == 2:
                b1, b2 = config_hparams["betas"][0], config_hparams["betas"][1]
            eps = (opt_src.get("eps") if opt_src else None) or config_hparams.get("epsilon")
            if type(b1) in (int, float) and 0.0 <= float(b1) < 1.0:
                model_cfg["beta1"] = float(b1)
            if type(b2) in (int, float) and 0.0 <= float(b2) < 1.0:
                model_cfg["beta2"] = float(b2)
            if type(eps) in (int, float) and float(eps) > 0.0:
                model_cfg["epsilon"] = float(eps)
            if opt_src and type(opt_src.get("amsgrad")) is bool:
                model_cfg["amsgrad"] = opt_src["amsgrad"]

    if mode == "training":
        lr_sched = _format_lr_schedule(schedules, config_hparams)
        if lr_sched:
            model_cfg["lr_schedule"] = lr_sched
            evidence.append(f"lr_schedule:{lr_sched['name']}")
        clip = signals.get("clip_grad_norm")
        if clip is None:
            clip = config_hparams.get("clip_grad_norm")
        if type(clip) in (int, float) and math.isfinite(float(clip)) and float(clip) > 0.0:
            model_cfg["clip_grad_norm"] = float(clip)
            evidence.append(f"clip_grad_norm:{clip}")

    # Output key / index (mutually exclusive)
    obs_outputs = [o for o in signals.get("observed_outputs", []) if o.get("target") in target_names]
    dict_keys = mod.get("returns_dict_keys", []) if mod else []
    tuple_len = mod.get("returns_tuple_len") if mod else None
    obs_key = next((o["output_key"] for o in obs_outputs if o.get("output_key")), None)
    obs_idx = next((o["output_index"] for o in obs_outputs if o.get("output_index") is not None), None)
    if dict_keys:
        if obs_key and obs_key in dict_keys:
            model_cfg["output_key"] = obs_key
        else:
            pref = next((k for k in _PREFERRED_OUTPUT_KEYS if k in dict_keys), dict_keys[0])
            model_cfg["output_key"] = pref
        evidence.append(f"output_key:{model_cfg['output_key']}")
    elif obs_key:
        model_cfg["output_key"] = obs_key
        evidence.append(f"output_key:{obs_key}")
    elif tuple_len is not None and tuple_len >= 2:
        model_cfg["output_index"] = obs_idx if (type(obs_idx) is int and 0 <= obs_idx < tuple_len) else 0
        evidence.append(f"output_index:{model_cfg['output_index']}")

    # Compiler policy flags from AST signals
    if tree_flags["has_dropout"]:
        model_cfg["dropout"] = "rng" if mode == "training" else "eval"
        evidence.append(f"dropout:{model_cfg['dropout']}")
    if tree_flags["has_inplace"]:
        model_cfg["allow_inplace"] = True
        evidence.append("allow_inplace:true")
    if tree_flags["uses_autograd_fn"]:
        model_cfg["autograd_functions"] = "differentiate"
        evidence.append("autograd_functions:differentiate")
    if tree_flags["has_fp64_init"] or (factory_info and factory_info.get("has_fp64_init")):
        model_cfg["prepare"] = "auto_cpu_fp32"
        evidence.append("prepare:auto_cpu_fp32")

    # Custom ops called inside this module tree
    called = set(tree_flags["called_helpers"])
    rel_ops = [op for op in matched_custom_ops if op["replace"].rpartition(":")[2] in called]
    if rel_ops:
        model_cfg["custom_ops"] = rel_ops
        for op in rel_ops:
            evidence.append(f"custom_op:{op['replace']}->{op['kernel']}")

    training_contract_present = bool(mode == "training" and (chosen_loss is not None or opt_name is not None))
    return has_train_loop, training_contract_present, evidence


def _candidate_raw_evidence(cand_meta: dict) -> float:
    score = 0.0
    if cand_meta["entrypoint_hint_match"]:
        score += 10.0
    if cand_meta["observed_call_site"]:
        score += 4.0
    if cand_meta["has_example_inputs"]:
        score += 3.0
    if cand_meta["config_model_match"]:
        score += 3.0
    if cand_meta["is_factory"]:
        score += 1.5
    if cand_meta["has_shapes"]:
        score += 1.0
    return score


def synthesize_candidates(
    context: dict,
    report: dict | None,
    *,
    entrypoint: str | None = None,
    input_shapes: list[list[int]] | None = None,
) -> list[dict]:
    """Synthesize evidence-grounded ``[model]`` candidates with 20-dim feature vectors."""
    symbols = context.get("symbols", {}) if isinstance(context, dict) else {}
    modules: list[dict] = symbols.get("modules", [])
    factories: list[dict] = symbols.get("factories", [])
    dataclasses_list: list[dict] = symbols.get("dataclasses", [])
    config_files: list[dict] = symbols.get("config_files", [])
    signals: dict = symbols.get("training_signals", {})
    custom_kernels: dict = symbols.get("custom_kernels", {})
    matched_custom_ops: list[dict] = custom_kernels.get("matched_custom_ops", [])

    modules_by_name: dict[str, dict] = {m["name"]: m for m in modules}
    dcs_by_name: dict[str, dict] = {d["name"]: d for d in dataclasses_list}
    top_all = [m for m in modules if m.get("is_top_level", True)]
    non_loss_top = [m for m in top_all if not m.get("is_loss_module", False)]
    top_modules = non_loss_top or top_all
    if not top_modules and modules:
        top_modules = list(modules)

    merged_cfg_hparams: dict = {}
    for cfg in config_files:
        for k, v in (cfg.get("hparams") or {}).items():
            merged_cfg_hparams.setdefault(k, v)

    hint_file: str | None = None
    hint_factory: str | None = None
    if entrypoint:
        if ":" in entrypoint:
            hint_file, _, hint_factory = entrypoint.rpartition(":")
        else:
            hint_file = entrypoint

    explicit_shapes = _valid_shapes_list(input_shapes) if input_shapes is not None else None
    train_obs: list[dict] = signals.get("train_observations", [])
    model_insts: list[dict] = signals.get("model_instantiations", [])
    example_inputs: list[dict] = signals.get("example_inputs", [])
    argparse_defaults: dict = signals.get("argparse_defaults", {})

    # Enumerate candidate specs: (entry_file, factory_name, is_factory, factory_info, mod_info, extra_kwargs, extra_args, extra_cfg)
    raw_specs: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add_spec(
        entry_file: str,
        fac_name: str,
        is_fac: bool,
        fac_info: dict | None,
        mod_info: dict | None,
        *,
        factory_args: list | None = None,
        factory_kwargs: dict | None = None,
        factory_config: dict | None = None,
        reg_key: str | None = None,
    ) -> None:
        key = (entry_file, fac_name, reg_key or "")
        if key in seen_keys:
            return
        seen_keys.add(key)
        raw_specs.append({
            "entry_file": entry_file,
            "factory_name": fac_name,
            "is_factory": is_fac,
            "factory_info": fac_info,
            "mod": mod_info,
            "factory_args": list(factory_args or []),
            "factory_kwargs": dict(factory_kwargs or {}),
            "factory_config": dict(factory_config) if factory_config else None,
            "reg_key": reg_key,
        })

    modules_covered_by_factory: set[tuple[str, str]] = set()
    for fac in factories:
        primary_mod = modules_by_name.get(fac.get("returns_module"))
        if bindings := fac.get("registry_bindings"):
            param_name = fac.get("registry_parameter")
            # Check if observation, config file, argparse, or default selects a key
            observed_keys = []
            for obs in train_obs:
                if (obs.get("target_file"), obs.get("target")) == (fac["file"], fac["name"]) and obs.get("constructor_resolved"):
                    key = _registry_key(fac, obs)
                    if isinstance(key, str) and key in bindings and key not in observed_keys:
                        observed_keys.append(key)
            keys_to_emit = observed_keys
            if not keys_to_emit and param_name is not None:
                for src in (merged_cfg_hparams, argparse_defaults, fac.get("defaults", {})):
                    key = next((src[k] for k in (param_name, "model_name", "model", "arch", "name")
                                if isinstance(src.get(k), str) and src[k] in bindings), None)
                    if key is not None:
                        keys_to_emit = [key]
                        break
            for rk in keys_to_emit or list(bindings):
                m_obj = modules_by_name.get(bindings[rk], primary_mod)
                fkw = {}
                if param_name and not observed_keys and fac.get("defaults", {}).get(param_name) != rk:
                    fkw[param_name] = rk
                _add_spec(fac["file"], fac["name"], True, fac, m_obj, factory_kwargs=fkw, reg_key=rk)
            modules_covered_by_factory.update((fac["file"], name) for name in bindings.values())
        else:
            _add_spec(fac["file"], fac["name"], True, fac, primary_mod)
            if primary_mod:
                modules_covered_by_factory.add((primary_mod["file"], primary_mod["name"]))

    for mod in top_modules:
        direct_obs = any((o.get("target_file"), o.get("target")) == (mod["file"], mod["name"])
                         and not o.get("is_factory") for o in train_obs)
        direct_hint = hint_factory == mod["name"] and (hint_file is None or hint_file == mod["file"])
        if (mod["file"], mod["name"]) not in modules_covered_by_factory or direct_obs or direct_hint:
            _add_spec(mod["file"], mod["name"], False, None, mod)

    if hint_file and hint_factory:
        if not any(s["entry_file"] == hint_file and s["factory_name"] == hint_factory for s in raw_specs):
            mod_guess = modules_by_name.get(hint_factory)
            _add_spec(hint_file, hint_factory, mod_guess is None, None, mod_guess)

    # Also inspect report candidates if AST missed anything
    if isinstance(report, dict) and not raw_specs:
        for rc in report.get("candidates", []):
            ep = rc.get("entrypoint")
            fa = rc.get("factory")
            if ep and fa:
                _add_spec(ep, fa, fa not in modules_by_name, None, modules_by_name.get(fa))

    unique_top = len(top_modules) == 1
    total_modules = max(1, len(modules))

    built: list[dict] = []
    for spec in raw_specs:
        entry_file = spec["entry_file"]
        fac_name = spec["factory_name"]
        is_fac = spec["is_factory"]
        fac_info = spec["factory_info"]
        mod = spec["mod"]
        target_mod_name = mod["name"] if mod else fac_name
        target_names = {fac_name, target_mod_name}

        evidence: list[str] = [f"{'factory' if is_fac else 'module'}:{entry_file}:{fac_name}"]
        tree_flags = _module_tree_flags(mod, modules_by_name)
        dims, used_cfg_file = _collect_dim_pool(mod, symbols)

        # Match train observations and direct instantiations for this factory or module
        target_key = (entry_file, fac_name)
        module_key = (mod["file"], target_mod_name) if mod else target_key
        registry_key = spec["reg_key"]

        def match_calls(rows):
            direct, indirect = [], []
            for row in rows:
                key = (row.get("target_file"), row.get("target"))
                if key == target_key:
                    if (registry_key is None or fac_info.get("registry_parameter") is None
                            or _registry_key(fac_info, row) == registry_key):
                        direct.append(row)
                elif key == module_key and registry_key is None:
                    indirect.append(row)
            return direct or indirect

        matching_obs = match_calls(train_obs)
        matching_inst = match_calls(model_insts)
        # Match example_inputs in same file (or repo-wide if unique top-level model)
        matching_ex = [
            ex for ex in example_inputs
            if ex["file"] == entry_file or (mod and ex["file"] == mod["file"]) or unique_top
        ]

        profiles = [p for p in signals.get("inference_profiles", [])
                    if (p["target_file"], p["target"]) == (entry_file, fac_name)
                    and explicit_shapes is None and not matching_obs and not matching_ex]
        # Different calls can use distinct constructors as well as shapes.
        # Leave competing profiles to the bounded menu, never merge them.
        if profiles:
            matching_inst = profiles[:1]

        # Constructor args/kwargs/config
        f_args = list(spec["factory_args"])
        f_kwargs = dict(spec["factory_kwargs"])
        f_cfg = dict(spec["factory_config"]) if spec["factory_config"] else None
        for src_obs in (matching_obs[0] if matching_obs else None, matching_inst[0] if matching_inst else None):
            if src_obs is None:
                continue
            if src_obs.get("factory_args") and not f_args:
                f_args = list(src_obs["factory_args"])
            if src_obs.get("factory_kwargs"):
                for k, v in src_obs["factory_kwargs"].items():
                    f_kwargs.setdefault(k, v)
            if src_obs.get("factory_config") and not f_cfg:
                f_cfg = dict(src_obs["factory_config"])

        # Fallback: single dict config param matched against single YAML/JSON config file
        if not is_fac and mod and not f_args and not f_cfg:
            req_init = [p for p in mod.get("init_params", []) if p not in (mod.get("init_defaults") or {})]
            init_keys = set(mod.get("init_config_keys", []))
            if (
                len(req_init) == 1
                and req_init[0] in ("cfg", "config", "hparams")
                and not mod.get("init_config_cls")
                and len(config_files) == 1
                and isinstance(config_files[0].get("raw"), dict)
                and init_keys
            ):
                raw_cfg = config_files[0]["raw"]
                sub_model = raw_cfg.get("model")
                if isinstance(sub_model, dict) and init_keys.issubset(sub_model.keys()):
                    f_args = [sub_model]
                    evidence.append(f"yaml_model_cfg:{config_files[0]['file']}")
                elif init_keys.issubset(raw_cfg.keys()):
                    f_args = [raw_cfg]
                    evidence.append(f"yaml_cfg:{config_files[0]['file']}")

        # Dataclass factory_config synthesis if required by factory or __init__
        cfg_cls_name = (fac_info.get("config_cls") if fac_info else None) or (mod.get("init_config_cls") if mod else None)
        if cfg_cls_name and not f_cfg and cfg_cls_name in dcs_by_name:
            params_src = fac_info["params"] if fac_info else (mod["init_params"] if mod else [])
            defaults_src = fac_info["defaults"] if fac_info else (mod["init_defaults"] if mod else {})
            if params_src and params_src[0] not in defaults_src:
                dc = dcs_by_name[cfg_cls_name]
                fc_kw = {}
                for fk in dc.get("fields", {}):
                    if fk in merged_cfg_hparams:
                        fc_kw[fk] = merged_cfg_hparams[fk]
                f_cfg = {"class": dc["name"], "kwargs": fc_kw}
                if dc["file"] != entry_file and dc.get("module"):
                    f_cfg["module"] = dc["module"]
                evidence.append(f"factory_config:{dc['name']}")

        # Synthesize input shapes, dtypes, ranges by evidence hierarchy
        shapes: list[list[int]] = []
        dtypes: list[str] = []
        ranges: list[list[int]] = []
        shape_strength = 0.0
        has_obs = bool(matching_obs)
        has_ex = bool(matching_ex)
        shapes_hint_match = explicit_shapes is not None

        if explicit_shapes is not None:
            shapes = [list(s) for s in explicit_shapes]
            if matching_obs and len(matching_obs[0]["inputs"]) == len(shapes):
                dtypes = [inp["dtype"] for inp in matching_obs[0]["inputs"]]
                ranges = [list(inp["range"]) for inp in matching_obs[0]["inputs"]]
            elif mod:
                fwd_args = mod.get("forward_args", [])
                int_set = set(mod.get("int_args", []))
                mask_set = set(mod.get("mask_args", []))
                dtypes = [
                    "i64" if (i < len(fwd_args) and fwd_args[i] in int_set)
                    else ("bool" if (i < len(fwd_args) and fwd_args[i] in mask_set) else "f32")
                    for i in range(len(shapes))
                ]
                ranges = _build_ranges(dtypes, mod, dims)
            else:
                dtypes = ["f32"] * len(shapes)
                ranges = [[0, 1] for _ in shapes]
            shape_strength = 1.0
            evidence.append(f"cli_input_shapes:{shapes}")
        elif matching_obs:
            inps = matching_obs[0]["inputs"]
            shapes = [list(inp["shape"]) for inp in inps]
            dtypes = [inp["dtype"] for inp in inps]
            ranges = [list(inp["range"]) for inp in inps]
            shape_strength = 1.0
            evidence.append(f"train_obs:{matching_obs[0]['file']}:{matching_obs[0]['line']}")
        elif matching_ex:
            inps = matching_ex[0]["inputs"]
            shapes = [list(inp["shape"]) for inp in inps]
            dtypes = [inp["dtype"] for inp in inps]
            ranges = [list(inp["range"]) for inp in inps]
            shape_strength = 0.90
            evidence.append(f"example_inputs:{matching_ex[0]['file']}:{matching_ex[0]['line']}")
        elif profiles:
            fields = ("inputs", "forward_method", "factory_args", "factory_kwargs", "factory_config")
            if all(all(row[key] == profiles[0][key] for key in fields) for row in profiles):
                profile = profiles[0]
                shapes = [list(t["shape"]) for t in profile["inputs"]]
                dtypes = [t["dtype"] for t in profile["inputs"]]
                ranges = [list(t["range"]) for t in profile["inputs"]]
                has_obs, shape_strength = True, 1.0
                evidence.append(f"inference_helper:{profile['file']}:{profile['line']}")
        elif mod is not None:
            shapes, dtypes, ranges, shape_strength, inf_ev = _infer_shapes_from_module_and_dims(
                mod, dims, symbols, used_cfg_file,
            )
            evidence.extend(inf_ev)

        # Build [model] config dict
        model_cfg: dict = {
            "entrypoint": entry_file,
            "factory": fac_name,
            "input_shapes": shapes,
            "math": "fp32",
        }
        if profiles and shapes and profiles[0]["forward_method"] != "forward":
            model_cfg["forward_method"] = profiles[0]["forward_method"]
        if f_args:
            model_cfg["factory_args"] = f_args
        if f_kwargs:
            model_cfg["factory_kwargs"] = f_kwargs
        if f_cfg:
            model_cfg["factory_config"] = f_cfg
        if dtypes and any(d != "f32" for d in dtypes):
            model_cfg["input_dtypes"] = dtypes
            if any(d == "i64" for d in dtypes):
                model_cfg["input_ranges"] = ranges

        has_train_loop, training_contract_present, tp_evidence = _synthesize_training_and_policy_fields(
            model_cfg, None if profiles else mod, fac_info, tree_flags,
            {} if profiles else signals, {} if profiles else merged_cfg_hparams, matched_custom_ops, target_names,
        )
        evidence.extend(tp_evidence)

        layer_ok, dtype_ok, multi_ok = _check_consistency(mod, shapes, dtypes)
        ep_match = bool(
            (hint_file is not None and entry_file == hint_file and (hint_factory is None or fac_name == hint_factory))
            or (hint_file is None and hint_factory is not None and fac_name == hint_factory)
        )
        cfg_model_name = merged_cfg_hparams.get("model_name")
        cfg_model_match = bool(
            isinstance(cfg_model_name, str)
            and (
                cfg_model_name.lower() in (fac_name.lower(), target_mod_name.lower())
                or (spec["reg_key"] and cfg_model_name == spec["reg_key"])
            )
        )
        cfg_evidence = cfg_model_match or (used_cfg_file and not isinstance(cfg_model_name, str))
        ref_count = (
            len(matching_obs)
            + len(matching_ex)
            + (1 if is_fac else 0)
            + (1 if cfg_model_match else 0)
            + len(model_cfg.get("custom_ops", []))
        )
        is_top = bool(mod.get("is_top_level", True)) if mod else True
        other_top = max(0, len(top_modules) - (1 if is_top else 0))
        non_composed_ratio = (1.0 - (other_top / total_modules)) if is_top else 0.0

        built.append({
            **({"input_profile": {key: profiles[0][key] for key in (
                "file", "line", "helper", "forward_method", "dataset_profile") if key in profiles[0]}}
               if profiles and shapes else {}),
            "model": model_cfg,
            "evidence": evidence,
            "observed_binding": (bool(matching_obs) and all(_matches_observed_call(model_cfg, call) for call in matching_obs)),
            "target_module": f"{target_mod_name}:{spec['reg_key']}" if spec["reg_key"] else target_mod_name,
            "has_shapes": bool(shapes),
            "meta": {
                "entrypoint_hint_match": ep_match,
                "observed_call_site": has_obs,
                "has_example_inputs": has_ex,
                "config_model_match": cfg_model_match,
                "is_factory": is_fac,
                "has_shapes": bool(shapes),
            },
            "features": {
                "is_factory": 1.0 if is_fac else 0.0,
                "is_top_level_module": 1.0 if is_top else 0.0,
                "observed_call_site": 1.0 if has_obs else 0.0,
                "has_example_inputs": 1.0 if has_ex else 0.0,
                "has_train_loop_evidence": 1.0 if has_train_loop else 0.0,
                "has_config_file_evidence": 1.0 if cfg_evidence else 0.0,
                "layer_dim_consistent": layer_ok,
                "dtype_inference_consistent": dtype_ok,
                "multi_input_complete": multi_ok,
                "has_custom_op_match": 1.0 if model_cfg.get("custom_ops") else 0.0,
                "training_contract_present": 1.0 if training_contract_present else 0.0,
                "entrypoint_hint_match": 1.0 if ep_match else 0.0,
                "shapes_hint_match": 1.0 if shapes_hint_match else 0.0,
                "unique_top_level_model": 1.0 if unique_top else 0.0,
                "competing_independent_models": 0.0,  # populated below
                "missing_shape_evidence": 0.0 if shapes else 1.0,
                "has_unsupported_while": 1.0 if tree_flags["has_while_loop"] else 0.0,
                "non_composed_ratio": round(non_composed_ratio, 4),
                "symbol_reference_count": min(1.0, ref_count / 5.0),
                "shape_evidence_strength": shape_strength,
            },
        })

    if entrypoint is None and input_shapes is None and any(c["observed_binding"] for c in built):
        # A concrete invocation identifies the application model. Keep other
        # observed entry points, including competing inference helper calls.
        observed_targets = {(call["target_file"], call["target"]) for call in (
            *train_obs, *signals.get("inference_profiles", []), *signals.get("indirect_calls", []),
        )}
        built = [c for c in built if (c["model"]["entrypoint"], c["model"]["factory"]) in observed_targets]

    # Compute competing_independent_models across distinct target modules
    best_by_target: dict[str, float] = {}
    for cand in built:
        tm = cand["target_module"]
        ev_score = _candidate_raw_evidence(cand["meta"])
        if tm not in best_by_target or ev_score > best_by_target[tm]:
            best_by_target[tm] = ev_score

    for cand in built:
        tm = cand["target_module"]
        my_ev = best_by_target[tm]
        competitors = sum(
            1 for other_tm, other_ev in best_by_target.items()
            if other_tm != tm and other_ev >= my_ev - 0.5
        )
        cand["features"]["competing_independent_models"] = min(1.0, competitors / 2.0)
        cand.pop("meta", None)

    return built


class LocalDiscoveryPolicy:
    """Calibrated linear/sigmoid candidate scorer with explicit abstention."""

    def __init__(self, policy_path: Path | str | None = None) -> None:
        self.weights: dict[str, float] = dict(DEFAULT_WEIGHTS)
        self.bias: float = DEFAULT_BIAS
        self.abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD
        self.margin_threshold: float = DEFAULT_MARGIN_THRESHOLD
        self.version: str = "1.0"

        path = Path(policy_path) if policy_path is not None else (Path(__file__).with_name("discovery_policy.json"))
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if isinstance(data.get("weights"), dict):
                        for k in FEATURE_NAMES:
                            if k in data["weights"] and type(data["weights"][k]) in (int, float):
                                self.weights[k] = float(data["weights"][k])
                    if type(data.get("bias")) in (int, float):
                        self.bias = float(data["bias"])
                    if type(data.get("abstention_threshold")) in (int, float):
                        self.abstention_threshold = float(data["abstention_threshold"])
                    if type(data.get("margin_threshold")) in (int, float):
                        self.margin_threshold = float(data["margin_threshold"])
                    if isinstance(data.get("version"), str):
                        self.version = data["version"]
            except (OSError, ValueError):
                pass

    def score(self, features: dict[str, float]) -> float:
        z = self.bias
        for name in FEATURE_NAMES:
            z += self.weights.get(name, 0.0) * float(features.get(name, 0.0))
        return _sigmoid(z)

    def rank(
        self,
        context: dict,
        report: dict | None,
        *,
        entrypoint: str | None = None,
        input_shapes: list[list[int]] | None = None,
    ) -> dict:
        candidates = synthesize_candidates(context, report, entrypoint=entrypoint, input_shapes=input_shapes)
        for cand in candidates:
            cand["confidence"] = round(self.score(cand["features"]), 6)

        candidates.sort(
            key=lambda c: (
                -c["confidence"],
                -c["features"].get("is_factory", 0.0),
                c["model"].get("entrypoint", ""),
                c["model"].get("factory", ""),
            )
        )

        if not candidates:
            return {
                "candidates": [],
                "abstained": True,
                "reason": "no_candidates",
                "top_confidence": 0.0,
                "margin": 0.0,
            }

        top = candidates[0]
        top_conf = float(top["confidence"])
        top_tm = top.get("target_module")
        other = next((c for c in candidates[1:] if c.get("target_module") != top_tm), None)
        margin = (top_conf - float(other["confidence"])) if other is not None else top_conf

        abstained = False
        reason: str | None = None
        if not top.get("has_shapes") or top["features"].get("missing_shape_evidence", 0.0) >= 0.5:
            abstained = True
            reason = "missing_shape_evidence"
        elif top["features"].get("has_unsupported_while", 0.0) >= 0.5:
            abstained = True
            reason = "unsupported_while_loop"
        elif top_conf < self.abstention_threshold:
            abstained = True
            reason = "low_confidence"
        elif other is not None and margin < self.margin_threshold:
            abstained = True
            reason = "ambiguous_competing_models"

        return {
            "candidates": candidates,
            "abstained": abstained,
            "reason": reason,
            "top_confidence": round(top_conf, 6),
            "margin": round(margin, 6),
        }
