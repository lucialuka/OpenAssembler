"""Static AST repository context extraction for assisted model discovery.

Pure stdlib analysis (zero user code execution). Extracts a structured,
bounded repository context covering constants (including tuple unpacking),
``nn.Module`` definitions, multi-statement and registry factories, config
dataclasses and JSON/YAML files, training signals, custom kernel matches,
and symbol-preserving Python excerpts.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re

from .discovery_inputs import loss_module

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_CONFIG_BYTES = 64 * 1024

_SECRET_BASENAMES = {
    ".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
    "credentials", "credentials.json", "secrets.json", "secrets.yaml",
    "secrets.yml", ".netrc", ".npmrc", ".pypirc",
}
_SECRET_SUFFIXES = {
    ".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".crt", ".der",
    ".csv", ".tsv", ".parquet", ".feather", ".arrow", ".sqlite", ".db",
    ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx", ".gguf",
    ".npy", ".npz", ".h5", ".hdf5", ".pkl", ".pickle", ".so", ".dylib",
    ".dll", ".o", ".a", ".exe", ".zip", ".tar", ".gz", ".bz2", ".xz",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".pdf", ".mp4",
    ".wav", ".mp3", ".whl", ".egg",
}
_SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", ".venv", "venv", "node_modules", "dist", "build",
    "output", ".openassembler",
}
_CONFIG_SUFFIXES = {".json", ".yaml", ".yml", ".toml"}
_DOC_SUFFIXES = {".md", ".rst", ".txt"}
_CUDA_SUFFIXES = {".cu", ".cuh"}


def _is_safe_repo_file(root: Path, path: Path, *, max_bytes: int = MAX_FILE_BYTES) -> Path | None:
    """Return relative Path if ``path`` is a safe regular file strictly inside ``root``."""
    try:
        if path.is_symlink():
            return None
        resolved_root = root.resolve()
        # Check every parent between root and path for symlinks.
        rel_raw = path.relative_to(root) if path.is_relative_to(root) else None
        if rel_raw is None:
            resolved = path.resolve()
            if not resolved.is_relative_to(resolved_root):
                return None
            rel_raw = resolved.relative_to(resolved_root)
        cur = resolved_root
        for part in rel_raw.parts:
            cur = cur / part
            if cur.is_symlink():
                return None
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_root):
            return None
        if not resolved.is_file():
            return None
        rel = resolved.relative_to(resolved_root)
        for part in rel.parts[:-1]:
            if part.startswith(".") or part in _SKIP_DIRS:
                return None
        name = rel.name
        lower_name = name.lower()
        if name.startswith(".") or lower_name in _SECRET_BASENAMES:
            return None
        if lower_name.startswith(".env") or lower_name.endswith(".secret"):
            return None
        if rel.suffix.lower() in _SECRET_SUFFIXES:
            return None
        stat = resolved.stat()
        if stat.st_size > max_bytes:
            return None
        return rel
    except (OSError, ValueError):
        return None


def _read_text_safe(path: Path, max_bytes: int = MAX_FILE_BYTES) -> str | None:
    """Read UTF-8 text if the file is not binary and fits within ``max_bytes``."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) > max_bytes or b"\x00" in raw[:8192]:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return raw.decode("utf-8", errors="replace")
        except Exception:
            return None


def _parse_yaml_scalar(raw: str):
    """Parse a simple YAML scalar value using stdlib only."""
    text = raw.strip()
    if not text:
        return None
    # Strip inline comment outside quotes
    if text[0] not in ("'", '"'):
        idx = text.find(" #")
        if idx != -1:
            text = text[:idx].strip()
    if not text:
        return None
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    low = text.lower()
    if low in ("null", "none", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in inner.split(",")]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        out = {}
        for part in inner.split(","):
            if ":" in part:
                k, _, v = part.partition(":")
                out[k.strip().strip("'\"")] = _parse_yaml_scalar(v)
        return out
    try:
        return int(text)
    except ValueError:
        pass
    try:
        val = float(text)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    return text


def _parse_simple_yaml(text: str) -> dict:
    """Minimal stdlib parser for nested key: value YAML configuration files."""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    last_list_key: tuple[int, dict, str] | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped in ("---", "..."):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if stripped.startswith("- "):
            if last_list_key and indent >= last_list_key[0]:
                _, target_dict, key = last_list_key
                val = _parse_yaml_scalar(stripped[2:])
                if isinstance(target_dict.get(key), list):
                    target_dict[key].append(val)
                else:
                    target_dict[key] = [val]
            continue
        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip().strip("'\"")
        if not key:
            continue
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        val_str = rest.strip()
        if not val_str or val_str.startswith("#"):
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
            last_list_key = (indent, parent, key)
        else:
            parent[key] = _parse_yaml_scalar(val_str)
            last_list_key = None
    return root


_CONFIG_KEY_ALIASES = {
    "batch_size": "batch_size", "batch": "batch_size", "bs": "batch_size",
    "micro_batch_size": "batch_size", "batch_size_per_gpu": "batch_size",
    "seq_len": "seq_len", "sequence_length": "seq_len", "block_size": "seq_len",
    "context_length": "seq_len", "max_seq_len": "seq_len", "max_len": "seq_len",
    "vocab_size": "vocab_size", "vocab": "vocab_size", "n_vocab": "vocab_size",
    "img_size": "img_size", "image_size": "img_size", "resolution": "img_size",
    "in_channels": "in_channels", "channels": "in_channels", "input_channels": "in_channels",
    "in_features": "in_features", "input_dim": "in_features", "in_dim": "in_features",
    "d_in": "in_features", "feature_dim": "in_features",
    "hidden_size": "hidden_size", "hidden_dim": "hidden_size", "d_model": "hidden_size",
    "embed_dim": "hidden_size", "n_embd": "hidden_size",
    "num_classes": "num_classes", "n_classes": "num_classes", "out_features": "num_classes",
    "lr": "learning_rate", "learning_rate": "learning_rate",
    "optimizer": "optimizer", "opt": "optimizer",
    "loss": "loss", "criterion": "loss",
    "momentum": "momentum", "weight_decay": "weight_decay", "wd": "weight_decay",
    "beta1": "beta1", "beta2": "beta2", "betas": "betas",
    "eps": "epsilon", "epsilon": "epsilon",
    "lr_schedule": "lr_schedule", "scheduler": "lr_schedule",
    "clip_grad_norm": "clip_grad_norm", "grad_clip": "clip_grad_norm", "max_grad_norm": "clip_grad_norm",
    "grad_clip_norm": "clip_grad_norm",
    "ignore_index": "ignore_index", "label_smoothing": "label_smoothing",
    "model_name": "model_name", "model": "model_name", "arch": "model_name",
    "entrypoint": "entrypoint", "factory": "factory",
    "input_shapes": "input_shapes", "input_shape": "input_shapes",
    "input_dtypes": "input_dtypes", "mode": "mode",
    "dropout": "dropout",
}


def _flatten_config_hparams(data: dict, prefix: str = "") -> dict:
    """Extract normalized hyperparameter keys from a nested config dict."""
    out: dict = {}
    for k, v in data.items():
        if not isinstance(k, str):
            continue
        low = k.lower()
        if isinstance(v, dict):
            nested = _flatten_config_hparams(v, f"{prefix}{k}.")
            for nk, nv in nested.items():
                out.setdefault(nk, nv)
            continue
        mapped = _CONFIG_KEY_ALIASES.get(low)
        if mapped:
            if mapped == "model_name" and not isinstance(v, str):
                continue
            if mapped == "img_size" and isinstance(v, (list, tuple)) and len(v) == 2 and all(type(x) is int and x > 0 for x in v):
                out.setdefault("height", v[0])
                out.setdefault("width", v[1])
                out[mapped] = v[0] if v[0] == v[1] else list(v)
                continue
            out[mapped] = v
    return out


_UNKNOWN = object()


def _dotted(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return f"{prefix}.{node.attr}" if prefix else ""
    return ""


def _is_json_primitive(val) -> bool:
    if val is None or type(val) in (bool, int, str):
        return True
    if type(val) is float:
        return math.isfinite(val)
    if isinstance(val, (list, tuple)):
        return len(val) <= 128 and all(_is_json_primitive(v) for v in val)
    if isinstance(val, dict):
        return len(val) <= 128 and all(isinstance(k, str) and _is_json_primitive(v) for k, v in val.items())
    return False


def _sanitize_config_tree(val, *, depth: int = 0):
    """Preserve JSON-safe nested config dicts/lists up to bounded depth and size."""
    if depth > 6:
        return None
    if val is None or type(val) in (bool, int, str):
        return val
    if type(val) is float:
        return val if math.isfinite(val) else None
    if isinstance(val, (list, tuple)):
        items = [_sanitize_config_tree(v, depth=depth + 1) for v in list(val)[:64]]
        return items
    if isinstance(val, dict):
        out: dict = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 128 or not isinstance(k, str):
                continue
            if type(v) is float and not math.isfinite(v):
                continue
            out[k] = _sanitize_config_tree(v, depth=depth + 1)
        return out
    return None


def _to_json_value(val):
    if isinstance(val, tuple):
        return [_to_json_value(v) for v in val]
    if isinstance(val, list):
        return [_to_json_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _to_json_value(v) for k, v in val.items()}
    return val


def _eval_const(node: ast.AST | None, env: dict[str, object], *, depth: int = 0):
    """Evaluate a pure Python AST expression against static ``env``."""
    if node is None or depth > 16:
        return _UNKNOWN
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None or type(v) in (bool, int, str):
            return v
        if type(v) is float and math.isfinite(v):
            return v
        return _UNKNOWN
    if isinstance(node, ast.Name):
        return env.get(node.id, _UNKNOWN)
    if isinstance(node, ast.Attribute):
        full = _dotted(node)
        if full in env:
            return env[full]
        base = _eval_const(node.value, env, depth=depth + 1)
        if isinstance(base, dict) and node.attr in base:
            return base[node.attr]
        return _UNKNOWN
    if isinstance(node, ast.UnaryOp):
        val = _eval_const(node.operand, env, depth=depth + 1)
        if val is _UNKNOWN:
            return _UNKNOWN
        try:
            if isinstance(node.op, ast.USub) and type(val) in (int, float):
                return -val
            if isinstance(node.op, ast.UAdd) and type(val) in (int, float):
                return +val
            if isinstance(node.op, ast.Not):
                return not val
            if isinstance(node.op, ast.Invert) and type(val) is int:
                return ~val
        except Exception:
            return _UNKNOWN
        return _UNKNOWN
    if isinstance(node, ast.BinOp):
        left = _eval_const(node.left, env, depth=depth + 1)
        right = _eval_const(node.right, env, depth=depth + 1)
        if left is _UNKNOWN or right is _UNKNOWN:
            return _UNKNOWN
        try:
            if isinstance(node.op, ast.Add):
                if type(left) in (int, float) and type(right) in (int, float):
                    return left + right
                if isinstance(left, str) and isinstance(right, str):
                    return left + right
                if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
                    return list(left) + list(right)
            elif isinstance(node.op, ast.Sub) and type(left) in (int, float) and type(right) in (int, float):
                return left - right
            elif isinstance(node.op, ast.Mult):
                if type(left) in (int, float) and type(right) in (int, float):
                    return left * right
            elif isinstance(node.op, ast.FloorDiv) and type(left) in (int, float) and type(right) in (int, float) and right != 0:
                res = left // right
                return int(res) if type(left) is int and type(right) is int else res
            elif isinstance(node.op, ast.Div) and type(left) in (int, float) and type(right) in (int, float) and right != 0:
                res = left / right
                return res if math.isfinite(res) else _UNKNOWN
            elif isinstance(node.op, ast.Mod) and type(left) in (int, float) and type(right) in (int, float) and right != 0:
                return left % right
            elif isinstance(node.op, ast.Pow) and type(left) in (int, float) and type(right) is int and 0 <= right <= 24:
                res = left ** right
                return res if (type(res) is int and abs(res) <= 10**12) or (type(res) is float and math.isfinite(res)) else _UNKNOWN
            elif isinstance(node.op, ast.LShift) and type(left) is int and type(right) is int and 0 <= right <= 24:
                return left << right
            elif isinstance(node.op, ast.RShift) and type(left) is int and type(right) is int and 0 <= right <= 24:
                return left >> right
        except Exception:
            return _UNKNOWN
        return _UNKNOWN
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_eval_const(elt, env, depth=depth + 1) for elt in node.elts]
        if any(item is _UNKNOWN for item in items):
            return _UNKNOWN
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                continue
            ek = _eval_const(k, env, depth=depth + 1)
            ev = _eval_const(v, env, depth=depth + 1)
            if type(ek) is str and ev is not _UNKNOWN:
                out[ek] = ev
            else:
                return _UNKNOWN
        return out
    if isinstance(node, ast.Subscript):
        base = _eval_const(node.value, env, depth=depth + 1)
        idx = _eval_const(node.slice, env, depth=depth + 1)
        if base is not _UNKNOWN and idx is not _UNKNOWN:
            try:
                if isinstance(base, (list, tuple)) and type(idx) is int:
                    return base[idx]
                if isinstance(base, dict) and idx in base:
                    return base[idx]
            except (IndexError, KeyError, TypeError):
                return _UNKNOWN
        return _UNKNOWN
    if isinstance(node, ast.IfExp):
        cond = _eval_const(node.test, env, depth=depth + 1)
        if type(cond) is bool:
            return _eval_const(node.body if cond else node.orelse, env, depth=depth + 1)
        return _UNKNOWN
    if isinstance(node, ast.Call):
        fn = _dotted(node.func)
        args = [_eval_const(a, env, depth=depth + 1) for a in node.args]
        if any(a is _UNKNOWN for a in args) or node.keywords:
            return _UNKNOWN
        try:
            if fn == "int" and len(args) == 1 and type(args[0]) in (int, float, str):
                return int(args[0])
            if fn == "float" and len(args) == 1 and type(args[0]) in (int, float, str):
                val = float(args[0])
                return val if math.isfinite(val) else _UNKNOWN
            if fn == "abs" and len(args) == 1 and type(args[0]) in (int, float):
                return abs(args[0])
            if fn == "min" and args and all(type(a) in (int, float) for a in args):
                return min(args)
            if fn == "max" and args and all(type(a) in (int, float) for a in args):
                return max(args)
            if fn == "len" and len(args) == 1 and isinstance(args[0], (list, tuple, str, dict)):
                return len(args[0])
            if fn == "tuple" and len(args) == 1 and isinstance(args[0], (list, tuple)):
                return tuple(args[0])
            if fn == "list" and len(args) == 1 and isinstance(args[0], (list, tuple)):
                return list(args[0])
            if fn == "math.ceil" and len(args) == 1 and type(args[0]) in (int, float):
                return math.ceil(args[0])
            if fn == "math.floor" and len(args) == 1 and type(args[0]) in (int, float):
                return math.floor(args[0])
            if fn == "math.prod" and len(args) == 1 and isinstance(args[0], (list, tuple)):
                if all(type(x) in (int, float) for x in args[0]):
                    return math.prod(args[0])
        except Exception:
            return _UNKNOWN
    return _UNKNOWN


def _assign_const_target(target: ast.AST, value: object, env: dict[str, object]) -> None:
    """Bind static values to assignment targets, including nested tuple unpacking."""
    if value is _UNKNOWN:
        return
    if isinstance(target, ast.Name):
        env[target.id] = value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)):
        if len(target.elts) == len(value):
            for elt, item in zip(target.elts, value):
                _assign_const_target(elt, item, env)


def _eval_assign_value(target: ast.AST, value_node: ast.AST, env: dict[str, object]) -> None:
    """Assign either evaluated tuple/scalar or element-wise tuple unpacking."""
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value_node, (ast.Tuple, ast.List)):
        if len(target.elts) == len(value_node.elts):
            for t_elt, v_elt in zip(target.elts, value_node.elts):
                _eval_assign_value(t_elt, v_elt, env)
            return
    val = _eval_const(value_node, env)
    if val is not _UNKNOWN:
        _assign_const_target(target, val, env)


def _is_valid_shape(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and 0 < len(value) <= 8
        and all(type(d) is int and 0 < d <= 2**28 for d in value)
        and math.prod(value) <= 2**28
    )


_INPLACE_METHODS = {
    "add_", "sub_", "mul_", "div_", "relu_", "silu_", "gelu_", "sigmoid_", "tanh_",
    "zero_", "fill_", "clamp_", "clamp_min_", "clamp_max_", "copy_", "masked_fill_",
    "scatter_", "scatter_add_", "index_put_", "index_add_", "index_copy_", "erf_",
    "exp_", "log_", "sqrt_", "pow_", "abs_", "neg_", "floor_", "ceil_", "round_",
    "bernoulli_", "uniform_", "normal_",
}
_LAYER_SPECS = {
    "Linear": ("linear", 0, 1),
    "LazyLinear": ("linear", None, 0),
    "Conv1d": ("conv1d", 0, 1),
    "Conv2d": ("conv2d", 0, 1),
    "Conv3d": ("conv3d", 0, 1),
    "ConvTranspose1d": ("conv1d", 0, 1),
    "ConvTranspose2d": ("conv2d", 0, 1),
    "Embedding": ("embedding", 0, 1),
    "BatchNorm1d": ("bn1d", 0, 0),
    "BatchNorm2d": ("bn2d", 0, 0),
    "LayerNorm": ("layernorm", 0, 0),
    "RMSNorm": ("rmsnorm", 0, 0),
    "GroupNorm": ("groupnorm", 1, 1),
    "MultiheadAttention": ("mha", 0, 0),
    "LSTM": ("rnn", 0, 1),
    "GRU": ("rnn", 0, 1),
    "RNN": ("rnn", 0, 1),
}
_DROPOUT_CLASSES = {"Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout"}
_CONFIG_NAME_RE = re.compile(r"(config|cfg|hparams|hyperparams|options|settings|params|args)$", re.I)


def _base_short_names(cls_node: ast.ClassDef, imports: dict[str, str]) -> list[str]:
    names = []
    for base in cls_node.bases:
        d = _dotted(base)
        head, _, tail = d.partition(".")
        resolved = imports.get(head, head) + (f".{tail}" if tail else "")
        names.append(resolved)
        names.append(d.rsplit(".", 1)[-1])
    return names


def _is_nn_module(cls_node: ast.ClassDef, imports: dict[str, str], known_modules: set[str]) -> bool:
    for name in _base_short_names(cls_node, imports):
        if name in ("nn.Module", "torch.nn.Module", "torch.nn.modules.module.Module", "Module"):
            return True
        if name in known_modules or name.rsplit(".", 1)[-1] in known_modules:
            return True
    return False


def _is_autograd_function(cls_node: ast.ClassDef, imports: dict[str, str]) -> bool:
    for name in _base_short_names(cls_node, imports):
        if name in ("torch.autograd.Function", "autograd.Function", "Function"):
            return True
    return False


def _import_target(name: str, imports: dict[str, str]) -> str:
    first, sep, tail = name.partition(".")
    return imports.get(first, first) + sep + tail


def _is_dataclass_node(cls_node: ast.ClassDef, imports: dict[str, str]) -> bool:
    for dec in cls_node.decorator_list:
        d = _dotted(dec.func if isinstance(dec, ast.Call) else dec)
        if _import_target(d, imports).endswith("dataclass"):
            return True
    return False


def _has_fp64_marker(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in ("float64", "double"):
            return True
        if isinstance(sub, ast.Name) and sub.id in ("float64",):
            return True
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "double":
            return True
    return False


def _parse_layer_call(call: ast.Call, env: dict[str, object]) -> dict | None:
    dotted = _dotted(call.func)
    short = dotted.rsplit(".", 1)[-1]
    if short not in _LAYER_SPECS:
        return None
    kind, in_idx, out_idx = _LAYER_SPECS[short]
    pos = [_eval_const(a, env) for a in call.args]
    kw = {k.arg: _eval_const(k.value, env) for k in call.keywords if k.arg}
    in_dim = None
    out_dim = None
    if in_idx is not None:
        if in_idx < len(pos) and pos[in_idx] is not _UNKNOWN:
            in_dim = pos[in_idx]
        else:
            for kname in ("in_features", "in_channels", "num_embeddings", "num_features", "normalized_shape", "embed_dim", "input_size", "num_channels"):
                if kname in kw and kw[kname] is not _UNKNOWN:
                    in_dim = kw[kname]
                    break
    if out_idx is not None:
        if out_idx < len(pos) and pos[out_idx] is not _UNKNOWN:
            out_dim = pos[out_idx]
        else:
            for kname in ("out_features", "out_channels", "embedding_dim", "hidden_size"):
                if kname in kw and kw[kname] is not _UNKNOWN:
                    out_dim = kw[kname]
                    break
    info: dict = {"kind": kind, "class": short}
    if isinstance(in_dim, (list, tuple)) and len(in_dim) == 1 and type(in_dim[0]) is int:
        in_dim = in_dim[0]
    if type(in_dim) is int and in_dim > 0:
        info["in_dim"] = in_dim
    if type(out_dim) is int and out_dim > 0:
        info["out_dim"] = out_dim
    if kind == "embedding":
        if type(in_dim) is int and in_dim > 0:
            info["vocab_size"] = in_dim
        if type(out_dim) is int and out_dim > 0:
            info["embed_dim"] = out_dim
    return info


def _extract_func_params(fn: ast.FunctionDef, env: dict[str, object], *, skip_self: bool = False) -> tuple[list[str], dict]:
    args = list(fn.args.posonlyargs) + list(fn.args.args)
    defaults_offset = len(args) - len(fn.args.defaults)
    params: list[str] = []
    defaults: dict = {}
    for idx, arg in enumerate(args):
        if skip_self and idx == 0 and arg.arg in ("self", "cls"):
            continue
        params.append(arg.arg)
        d_idx = idx - defaults_offset
        if d_idx >= 0:
            val = _eval_const(fn.args.defaults[d_idx], env)
            if val is not _UNKNOWN and _is_json_primitive(val):
                defaults[arg.arg] = _to_json_value(val)
    for arg, d_node in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        params.append(arg.arg)
        if d_node is not None:
            val = _eval_const(d_node, env)
            if val is not _UNKNOWN and _is_json_primitive(val):
                defaults[arg.arg] = _to_json_value(val)
    return params, defaults


def _extract_dataclasses(rel: str, tree: ast.Module, imports: dict[str, str], env: dict[str, object], known_modules: set[str]) -> list[dict]:
    found: list[dict] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if _is_nn_module(node, imports, known_modules) or _is_autograd_function(node, imports):
            continue
        is_dc = _is_dataclass_node(node, imports)
        is_cfg_name = bool(_CONFIG_NAME_RE.search(node.name))
        fields: dict = {}
        field_factories: dict[str, str] = {}
        local_env = dict(env)
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                if stmt.value is not None:
                    value = stmt.value
                    if is_dc and isinstance(value, ast.Call):
                        if _import_target(_dotted(value.func), imports) == "dataclasses.field":
                            factory = next((kw.value for kw in value.keywords if kw.arg == "default_factory"), None)
                            factory_name = _dotted(factory)
                            if factory_name:
                                field_factories[stmt.target.id] = factory_name
                            value = next((kw.value for kw in value.keywords if kw.arg == "default"), None)
                    val = _eval_const(value, local_env)
                    if val is not _UNKNOWN and _is_json_primitive(val):
                        fields[stmt.target.id] = _to_json_value(val)
                        local_env[stmt.target.id] = val
                elif is_dc:
                    fields[stmt.target.id] = None
            elif isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        val = _eval_const(stmt.value, local_env)
                        if val is not _UNKNOWN and _is_json_primitive(val):
                            fields[tgt.id] = _to_json_value(val)
                            local_env[tgt.id] = val
        if is_dc or (is_cfg_name and fields):
            parts = list(Path(rel).with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts.pop()
            mod_name = ".".join(parts)
            found.append({
                "file": rel,
                "module": mod_name,
                "line": node.lineno,
                "end_line": getattr(node, "end_lineno", node.lineno),
                "name": node.name,
                "is_dataclass": is_dc,
                "fields": fields,
                "field_factories": field_factories,
            })
    return found


def _resolve_dataclass_defaults(dataclasses_list, units, module_to_rel):
    """Follow repository dataclass factories without importing them or calling arbitrary functions."""
    definitions = {}
    for entry in dataclasses_list:
        factories = entry.pop("field_factories")
        if entry["is_dataclass"]:
            definitions[entry["file"], entry["name"]] = entry["fields"], factories

    def read_fields(key, active, budget):
        fields, factories = definitions[key]
        result = dict(fields)
        imports = units[key[0]]["imports"]
        for field, factory in factories.items():
            module, _, name = _import_target(factory, imports).rpartition(".")
            target = (module_to_rel.get(module) if module else key[0], name)
            if target in definitions and target not in active and budget[0] and len(active) < 16:
                budget[0] -= 1
                result[field] = read_fields(target, active | {target}, budget)
        return result

    for entry in dataclasses_list:
        if entry["is_dataclass"]:
            key = entry["file"], entry["name"]
            entry["fields"] = read_fields(key, {key}, [64])


def _analyze_module_class(
    rel: str,
    cls_node: ast.ClassDef,
    imports: dict[str, str],
    env: dict[str, object],
    all_module_names: set[str],
    autograd_names: set[str],
    dataclasses_by_name: dict[str, dict],
    top_func_names: set[str],
    helpers_with_while: set[str],
) -> dict:
    init_fn: ast.FunctionDef | None = None
    fwd_fn: ast.FunctionDef | None = None
    alt_forward_methods: list[str] = []
    for stmt in cls_node.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == "__init__":
                init_fn = stmt
            elif stmt.name == "forward":
                fwd_fn = stmt
            elif stmt.name.startswith("forward_"):
                alt_forward_methods.append(stmt.name)

    init_params: list[str] = []
    init_defaults: dict = {}
    init_env = dict(env)
    init_config_cls: str | None = None
    init_config_keys: list[str] = []
    if init_fn is not None:
        init_params, init_defaults = _extract_func_params(init_fn, env, skip_self=True)
        init_env.update(init_defaults)
        cfg_param = init_params[0] if init_params else None
        if cfg_param:
            seen_keys: list[str] = []
            for sub in ast.walk(init_fn):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id == cfg_param:
                    if isinstance(sub.slice, ast.Constant) and type(sub.slice.value) is str and sub.slice.value not in seen_keys:
                        seen_keys.append(sub.slice.value)
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "get":
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id == cfg_param and sub.args:
                        if isinstance(sub.args[0], ast.Constant) and type(sub.args[0].value) is str and sub.args[0].value not in seen_keys:
                            seen_keys.append(sub.args[0].value)
            init_config_keys = seen_keys[:32]
        # Bind dataclass defaults when __init__ takes a config parameter
        for arg in list(init_fn.args.posonlyargs) + list(init_fn.args.args) + list(init_fn.args.kwonlyargs):
            if arg.arg in ("self", "cls"):
                continue
            ann = _dotted(arg.annotation).rsplit(".", 1)[-1] if arg.annotation else ""
            if ann in dataclasses_by_name:
                init_config_cls = ann
                fields = dataclasses_by_name[ann]["fields"]
                init_env[arg.arg] = fields
                for fk, fv in fields.items():
                    if fv is not None:
                        init_env[f"{arg.arg}.{fk}"] = fv
            elif (arg.annotation is None and not init_config_keys
                  and arg.arg in ("cfg", "config", "hparams", "args") and len(dataclasses_by_name) == 1):
                only_name, only_dc = next(iter(dataclasses_by_name.items()))
                init_config_cls = only_name
                init_env[arg.arg] = only_dc["fields"]
                for fk, fv in only_dc["fields"].items():
                    if fv is not None:
                        init_env[f"{arg.arg}.{fk}"] = fv

    layers_by_attr: dict[str, list[dict]] = {}
    input_layers: list[dict] = []
    composed_children: list[str] = []
    param_shapes: dict[str, list[int]] = {}
    has_dropout = False
    has_inplace = False
    has_fp64_init = False

    if init_fn is not None:
        has_fp64_init = _has_fp64_marker(init_fn)
        for stmt in init_fn.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                        val = _eval_const(stmt.value, init_env)
                        if val is not _UNKNOWN:
                            init_env[f"self.{tgt.attr}"] = val
                    else:
                        _eval_assign_value(tgt, stmt.value, init_env)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                _eval_assign_value(stmt.target, stmt.value, init_env)

        for node in ast.walk(init_fn):
            if isinstance(node, ast.Assign):
                attr_name = None
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                        attr_name = tgt.attr
                        break
                if attr_name and isinstance(node.value, ast.Call):
                    call_short = _dotted(node.value.func).rsplit(".", 1)[-1]
                    if call_short == "Sequential":
                        seq_layers = []
                        for arg in node.value.args:
                            if isinstance(arg, ast.Call):
                                li = _parse_layer_call(arg, init_env)
                                if li:
                                    li["attr"] = attr_name
                                    seq_layers.append(li)
                        if seq_layers:
                            layers_by_attr[attr_name] = seq_layers
                            input_layers.append(seq_layers[0])
                    elif call_short == "Parameter" and node.value.args and isinstance(node.value.args[0], ast.Call):
                        inner = node.value.args[0]
                        shape_vals = [_eval_const(a, init_env) for a in inner.args]
                        if len(shape_vals) == 1 and isinstance(shape_vals[0], (list, tuple)):
                            shape_vals = list(shape_vals[0])
                        if _is_valid_shape(shape_vals):
                            param_shapes[attr_name] = [int(d) for d in shape_vals]
                    else:
                        li = _parse_layer_call(node.value, init_env)
                        if li:
                            li["attr"] = attr_name
                            layers_by_attr[attr_name] = [li]
                            input_layers.append(li)
            if isinstance(node, ast.Call):
                short = _dotted(node.func).rsplit(".", 1)[-1]
                if short in all_module_names and short != cls_node.name and short not in composed_children:
                    composed_children.append(short)
                if short in _DROPOUT_CLASSES:
                    p_val = _eval_const(node.args[0], init_env) if node.args else None
                    for kw in node.keywords:
                        if kw.arg == "p":
                            p_val = _eval_const(kw.value, init_env)
                    if p_val != 0 and p_val != 0.0:
                        has_dropout = True
                for kw in node.keywords:
                    if kw.arg == "inplace" and _eval_const(kw.value, init_env) is True:
                        has_inplace = True
                    if kw.arg == "dropout":
                        dv = _eval_const(kw.value, init_env)
                        if isinstance(dv, (int, float)) and dv > 0:
                            has_dropout = True

    fwd_args: list[str] = []
    fwd_defaults: dict = {}
    mask_args: list[str] = []
    mask_hints: dict[str, dict] = {}
    int_args: list[str] = []
    arg_layers: dict[str, list[dict]] = {}
    reshape_dims: list[list[int]] = []
    uses_autograd_fn: list[str] = []
    returns_dict_keys: list[str] = []
    returns_tuple_len: int | None = None
    has_while_loop = False
    called_helpers: list[str] = []

    if fwd_fn is not None:
        fwd_args, fwd_defaults = _extract_func_params(fwd_fn, init_env, skip_self=True)
        fwd_arg_set = set(fwd_args)
        if _has_fp64_marker(fwd_fn):
            has_fp64_init = True
        for arg_node in list(fwd_fn.args.posonlyargs) + list(fwd_fn.args.args) + list(fwd_fn.args.kwonlyargs):
            if arg_node.arg in fwd_arg_set and arg_node.annotation is not None:
                ann_str = _dotted(arg_node.annotation).lower()
                if "bool" in ann_str and arg_node.arg not in mask_args:
                    mask_args.append(arg_node.arg)
                elif any(t in ann_str for t in ("long", "int64")) and arg_node.arg not in int_args:
                    int_args.append(arg_node.arg)

        for node in ast.walk(fwd_fn):
            if isinstance(node, ast.While):
                has_while_loop = True
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
                if isinstance(node.operand, ast.Name) and node.operand.id in fwd_arg_set:
                    if node.operand.id not in mask_args:
                        mask_args.append(node.operand.id)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                # Tensor augmented assignment like x += h is in-place; ignore int loop counters.
                if not (isinstance(node.value, ast.Constant) and type(node.value.value) is int):
                    has_inplace = True
            elif isinstance(node, ast.Call):
                dotted = _dotted(node.func)
                short = dotted.rsplit(".", 1)[-1]
                if short == "dropout" and ("F." in dotted or "functional" in dotted or dotted == "dropout"):
                    has_dropout = True
                if isinstance(node.func, ast.Attribute):
                    method = node.func.attr
                    if method in _INPLACE_METHODS and not dotted.startswith(("nn.init.", "torch.nn.init.", "init.")):
                        has_inplace = True
                    if method == "apply":
                        owner = _dotted(node.func.value).rsplit(".", 1)[-1]
                        if owner in autograd_names and owner not in uses_autograd_fn:
                            uses_autograd_fn.append(owner)
                    if method in ("reshape", "view"):
                        dims = [_eval_const(a, init_env) for a in node.args]
                        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
                            dims = list(dims[0])
                        if dims and all(type(d) is int and (d > 0 or d == -1) for d in dims):
                            reshape_dims.append([int(d) for d in dims])
                    if method == "logical_not" and isinstance(node.func.value, ast.Name):
                        if node.func.value.id in fwd_arg_set and node.func.value.id not in mask_args:
                            mask_args.append(node.func.value.id)
                    if method == "masked_fill" and node.args:
                        m_arg = node.args[0]
                        target_name = None
                        if isinstance(m_arg, ast.UnaryOp) and isinstance(m_arg.op, ast.Invert) and isinstance(m_arg.operand, ast.Name):
                            target_name = m_arg.operand.id
                        elif isinstance(m_arg, ast.Name):
                            target_name = m_arg.id
                        if target_name in fwd_arg_set:
                            if target_name not in mask_args:
                                mask_args.append(target_name)
                            hint: dict = {}
                            if reshape_dims:
                                hint["last_reshape"] = reshape_dims[-1]
                            if isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Attribute):
                                if isinstance(node.func.value.func.value, ast.Name) and node.func.value.func.value.id == "self":
                                    hint["receiver_attr"] = node.func.value.func.attr
                            mask_hints[target_name] = hint
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                        attr = node.func.attr
                        if attr in layers_by_attr and node.args and isinstance(node.args[0], ast.Name):
                            arg_name = node.args[0].id
                            if arg_name in fwd_arg_set:
                                first_layer = layers_by_attr[attr][0]
                                arg_layers.setdefault(arg_name, []).append(first_layer)
                                if first_layer["kind"] == "embedding" and arg_name not in int_args:
                                    int_args.append(arg_name)
                if short == "logical_not" and node.args and isinstance(node.args[0], ast.Name):
                    if node.args[0].id in fwd_arg_set and node.args[0].id not in mask_args:
                        mask_args.append(node.args[0].id)
                if short == "where" and node.args and isinstance(node.args[0], ast.Name):
                    if node.args[0].id in fwd_arg_set and node.args[0].id not in mask_args:
                        mask_args.append(node.args[0].id)
                if short in ("embedding", "one_hot") and node.args and isinstance(node.args[0], ast.Name):
                    if node.args[0].id in fwd_arg_set and node.args[0].id not in int_args:
                        int_args.append(node.args[0].id)
                for kw in node.keywords:
                    if kw.arg == "inplace" and _eval_const(kw.value, init_env) is True:
                        has_inplace = True
                if isinstance(node.func, ast.Name):
                    if node.func.id in top_func_names and node.func.id not in called_helpers:
                        called_helpers.append(node.func.id)
                    if node.func.id in helpers_with_while:
                        has_while_loop = True
            elif isinstance(node, ast.Return) and node.value is not None:
                if isinstance(node.value, ast.Dict):
                    keys = [_eval_const(k, init_env) for k in node.value.keys if k is not None]
                    str_keys = [k for k in keys if type(k) is str]
                    if str_keys and not returns_dict_keys:
                        returns_dict_keys = str_keys
                elif isinstance(node.value, ast.Tuple):
                    if returns_tuple_len is None and len(node.value.elts) >= 2:
                        returns_tuple_len = len(node.value.elts)

    return {
        "file": rel,
        "line": cls_node.lineno,
        "end_line": getattr(cls_node, "end_lineno", cls_node.lineno),
        "name": cls_node.name,
        "init_params": init_params,
        "init_defaults": init_defaults,
        "init_config_cls": init_config_cls,
        "init_config_keys": init_config_keys,
        "has_forward": fwd_fn is not None,
        "alt_forward_methods": alt_forward_methods,
        "is_loss_module": loss_module(rel, cls_node.name),
        "forward_args": fwd_args,
        "forward_defaults": fwd_defaults,
        "input_layers": input_layers,
        "layers_by_attr": layers_by_attr,
        "arg_layers": arg_layers,
        "param_shapes": param_shapes,
        "composed_children": composed_children,
        "is_top_level": True,
        "has_dropout": has_dropout,
        "has_inplace": has_inplace,
        "uses_autograd_fn": uses_autograd_fn,
        "returns_dict_keys": returns_dict_keys,
        "returns_tuple_len": returns_tuple_len,
        "mask_args": mask_args,
        "mask_hints": mask_hints,
        "int_args": int_args,
        "reshape_dims": reshape_dims,
        "has_fp64_init": has_fp64_init,
        "has_while_loop": has_while_loop,
        "called_helpers": called_helpers,
    }


def _extract_registries(tree: ast.Module, all_module_names: set[str]) -> dict[str, dict[str, str]]:
    """Find module-level dicts mapping string names to nn.Module classes."""
    registries: dict[str, dict[str, str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict):
            mapping: dict[str, str] = {}
            for k, v in zip(stmt.value.keys, stmt.value.values):
                if isinstance(k, ast.Constant) and type(k.value) is str:
                    vname = _dotted(v).rsplit(".", 1)[-1]
                    if vname in all_module_names:
                        mapping[k.value] = vname
            if mapping:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        registries[tgt.id] = mapping
    return registries


def _extract_factories(
    rel: str,
    tree: ast.Module,
    env: dict[str, object],
    all_module_names: set[str],
    dataclasses_by_name: dict[str, dict],
    registries: dict[str, dict[str, str]],
) -> list[dict]:
    factories: list[dict] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("_"):
            continue
        # Skip @kernel or @custom_op decorated functions — those are kernels, not model factories.
        is_kernel_or_op = False
        for dec in node.decorator_list:
            d = _dotted(dec.func if isinstance(dec, ast.Call) else dec).rsplit(".", 1)[-1]
            if d in ("kernel", "custom_op"):
                is_kernel_or_op = True
        if is_kernel_or_op:
            continue

        params, defaults = _extract_func_params(node, env, skip_self=False)
        local_env = dict(env)
        local_env.update(defaults)
        config_cls: str | None = None
        for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            ann = _dotted(arg.annotation).rsplit(".", 1)[-1] if arg.annotation else ""
            if ann in dataclasses_by_name:
                config_cls = ann
                local_env[arg.arg] = dataclasses_by_name[ann]["fields"]
                for fk, fv in dataclasses_by_name[ann]["fields"].items():
                    if fv is not None:
                        local_env[f"{arg.arg}.{fk}"] = fv

        var_to_module: dict[str, str] = {}
        var_to_registry: dict[str, tuple[str, list[str], str | None]] = {}
        returned_modules: list[str] = []
        uses_registry = False
        registry_name: str | None = None
        registry_keys: list[str] = []
        registry_parameter: str | None = None

        def _registry_lookup(rname, key_node):
            mapping = registries[rname]
            param = key_node.id if isinstance(key_node, ast.Name) and key_node.id in params else None
            key = _eval_const(key_node, local_env)
            keys = [key] if param is None and isinstance(key, str) and key in mapping else list(mapping)
            return rname, keys, param

        def _resolve_call_to_modules(call_node: ast.Call) -> list[str]:
            nonlocal uses_registry, registry_name, registry_keys, registry_parameter
            short = _dotted(call_node.func).rsplit(".", 1)[-1]
            if short in all_module_names:
                return [short]
            if isinstance(call_node.func, ast.Name) and call_node.func.id in var_to_registry:
                rname, rkeys, registry_parameter = var_to_registry[call_node.func.id]
                uses_registry = True
                registry_name = rname
                registry_keys = list(rkeys)
                return [registries[rname][k] for k in rkeys if k in registries.get(rname, {})]
            if isinstance(call_node.func, ast.Subscript) and isinstance(call_node.func.value, ast.Name):
                rname = call_node.func.value.id
                if rname in registries:
                    uses_registry = True
                    registry_name, registry_keys, registry_parameter = _registry_lookup(rname, call_node.func.slice)
                    return [registries[rname][key] for key in registry_keys]
            if isinstance(call_node.func, ast.Call) and isinstance(call_node.func.func, ast.Attribute):
                if call_node.func.func.attr == "get" and isinstance(call_node.func.func.value, ast.Name):
                    rname = call_node.func.func.value.id
                    if rname in registries:
                        uses_registry = True
                        key = call_node.func.args[0] if call_node.func.args else None
                        registry_name, registry_keys, registry_parameter = _registry_lookup(rname, key)
                        return [registries[rname][key] for key in registry_keys]
            return []

        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign):
                if isinstance(sub.value, ast.Call):
                    # Detect dataclass instantiation inside factory: cfg = ModelConfig(...)
                    short_v = _dotted(sub.value.func).rsplit(".", 1)[-1]
                    if short_v in dataclasses_by_name and config_cls is None:
                        config_cls = short_v
                    mods = _resolve_call_to_modules(sub.value)
                    if mods:
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name):
                                var_to_module[tgt.id] = mods[0]
                elif isinstance(sub.value, ast.Subscript) and isinstance(sub.value.value, ast.Name):
                    rname = sub.value.value.id
                    if rname in registries:
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name):
                                var_to_registry[tgt.id] = _registry_lookup(rname, sub.value.slice)
                elif isinstance(sub.value, ast.Name) and sub.value.id in var_to_module:
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            var_to_module[tgt.id] = var_to_module[sub.value.id]
            elif isinstance(sub, ast.Return) and sub.value is not None:
                ret = sub.value
                if isinstance(ret, ast.Call):
                    for m in _resolve_call_to_modules(ret):
                        if m not in returned_modules:
                            returned_modules.append(m)
                elif isinstance(ret, ast.Name) and ret.id in var_to_module:
                    m = var_to_module[ret.id]
                    if m not in returned_modules:
                        returned_modules.append(m)
                elif isinstance(ret, ast.Call) and isinstance(ret.func, ast.Attribute) and ret.func.attr in ("to", "eval", "train", "float", "double"):
                    if isinstance(ret.func.value, ast.Name) and ret.func.value.id in var_to_module:
                        m = var_to_module[ret.func.value.id]
                        if m not in returned_modules:
                            returned_modules.append(m)
                    elif isinstance(ret.func.value, ast.Call):
                        for m in _resolve_call_to_modules(ret.func.value):
                            if m not in returned_modules:
                                returned_modules.append(m)

        if returned_modules:
            registry_bindings = {key: registries[registry_name][key] for key in registry_keys} if registry_name else {}
            default_key = defaults.get(registry_parameter)
            primary = registry_bindings.get(default_key) if isinstance(default_key, str) else None
            factories.append({
                "file": rel,
                "line": node.lineno,
                "end_line": getattr(node, "end_lineno", node.lineno),
                "name": node.name,
                "params": params,
                "defaults": defaults,
                "returns_module": primary or returned_modules[0],
                "returns_modules": returned_modules,
                "uses_registry": uses_registry,
                "registry_name": registry_name,
                "registry_keys": registry_keys,
                "registry_bindings": registry_bindings,
                "registry_parameter": registry_parameter,
                "config_cls": config_cls,
                "has_fp64_init": _has_fp64_marker(node),
            })
    return factories


def _dtype_from_node(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    d = _dotted(node).lower()
    if any(k in d for k in ("bool",)):
        return "bool"
    if any(k in d for k in ("int64", "long", "int32", "int16", "int8", "int")):
        return "i64"
    if any(k in d for k in ("float", "bfloat", "half", "double")):
        return "f32"
    return None


def _apply_slice_to_shape(shape: list[int], slice_node: ast.AST, env: dict[str, object]) -> list[int] | None:
    """Compute resulting tensor shape after static indexing/slicing (e.g. ``tokens[:, :-1]``)."""
    elts = list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]
    out: list[int] = []
    dim_idx = 0
    expanded = False
    for pos, elt in enumerate(elts):
        if isinstance(elt, ast.Constant) and elt.value is Ellipsis:
            if expanded:
                return None
            expanded = True
            remaining = sum(not (isinstance(x, ast.Constant) and x.value is None)
                            for x in elts[pos + 1:])
            take = len(shape) - dim_idx - remaining
            if take < 0:
                return None
            out.extend(shape[dim_idx:dim_idx + take])
            dim_idx += take
            continue
        if isinstance(elt, ast.Constant) and elt.value is None:
            out.append(1)
            continue
        if dim_idx >= len(shape):
            return None
        cur = shape[dim_idx]
        dim_idx += 1
        if isinstance(elt, ast.Slice):
            lo = 0 if elt.lower is None else _eval_const(elt.lower, env)
            hi = cur if elt.upper is None else _eval_const(elt.upper, env)
            step = 1 if elt.step is None else _eval_const(elt.step, env)
            if type(lo) is not int or type(hi) is not int or type(step) is not int or step <= 0:
                return None
            if lo < 0:
                lo = max(0, cur + lo)
            if hi < 0:
                hi = max(0, cur + hi)
            lo = max(0, min(cur, lo))
            hi = max(0, min(cur, hi))
            length = max(0, (hi - lo + step - 1) // step)
            if length <= 0:
                return None
            out.append(length)
        else:
            idx = _eval_const(elt, env)
            if type(idx) is int and -cur <= idx < cur:
                continue  # integer indexing drops this axis
            return None
    if dim_idx < len(shape):
        out.extend(shape[dim_idx:])
    return out if _is_valid_shape(out) else None


def _eval_tensor_spec(node: ast.AST | None, env: dict[str, object], tensor_env: dict[str, dict]) -> dict | None:
    """Statically infer ``{shape, dtype, range}`` for a tensor expression."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        spec = tensor_env.get(node.id)
        return dict(spec) if spec else None
    if isinstance(node, ast.Subscript):
        base = _eval_tensor_spec(node.value, env, tensor_env)
        if base:
            new_shape = _apply_slice_to_shape(base["shape"], node.slice, env)
            if new_shape:
                return {"shape": new_shape, "dtype": base["dtype"], "range": list(base["range"])}
        return None
    if isinstance(node, ast.Compare):
        left = _eval_tensor_spec(node.left, env, tensor_env)
        if left:
            return {"shape": list(left["shape"]), "dtype": "bool", "range": [0, 2]}
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        inner = _eval_tensor_spec(node.operand, env, tensor_env)
        if inner:
            return {"shape": list(inner["shape"]), "dtype": "bool", "range": [0, 2]}
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_tensor_spec(node.left, env, tensor_env)
        if left:
            return left
        return _eval_tensor_spec(node.right, env, tensor_env)
    if isinstance(node, ast.Call):
        dotted = _dotted(node.func)
        short = dotted.rsplit(".", 1)[-1]
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        # Tensor method transforms: .to(...), .float(), .long(), .bool(), .reshape(...), .view(...)
        if isinstance(node.func, ast.Attribute) and not dotted.startswith(("torch.", "nn.", "F.")):
            base = _eval_tensor_spec(node.func.value, env, tensor_env)
            if base:
                if short in ("float", "half", "bfloat16", "double"):
                    return {"shape": list(base["shape"]), "dtype": "f32", "range": [0, 1]}
                if short in ("long", "int"):
                    return {"shape": list(base["shape"]), "dtype": "i64", "range": list(base["range"])}
                if short == "bool":
                    return {"shape": list(base["shape"]), "dtype": "bool", "range": [0, 2]}
                if short in ("to", "cuda", "cpu", "contiguous", "detach", "clone", "requires_grad_"):
                    dt = _dtype_from_node(kw.get("dtype")) or (_dtype_from_node(node.args[0]) if node.args else None)
                    return {"shape": list(base["shape"]), "dtype": dt or base["dtype"], "range": list(base["range"])}
                if short in ("reshape", "view"):
                    dims = [_eval_const(a, env) for a in node.args]
                    if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
                        dims = list(dims[0])
                    if dims and all(type(d) is int for d in dims):
                        total = math.prod(base["shape"])
                        if dims.count(-1) == 1:
                            known = math.prod(d for d in dims if d != -1)
                            if known > 0 and total % known == 0:
                                dims = [total // known if d == -1 else d for d in dims]
                        if _is_valid_shape(dims):
                            return {"shape": [int(d) for d in dims], "dtype": base["dtype"], "range": list(base["range"])}
                    return base
        # Factory functions: torch.randn, torch.zeros, torch.ones, torch.rand, torch.empty, torch.randint, torch.full, torch.arange
        if short in ("randn", "rand", "zeros", "ones", "empty"):
            size_node = kw.get("size")
            if size_node is not None:
                vals = _eval_const(size_node, env)
                shape = list(vals) if isinstance(vals, (list, tuple)) else [vals]
            else:
                vals = [_eval_const(a, env) for a in node.args]
                shape = list(vals[0]) if len(vals) == 1 and isinstance(vals[0], (list, tuple)) else vals
            if _is_valid_shape(shape):
                dt = _dtype_from_node(kw.get("dtype")) or "f32"
                rng = [0, 2] if dt == "bool" else [0, 1]
                return {"shape": [int(d) for d in shape], "dtype": dt, "range": rng}
        elif short == "full" and node.args:
            vals = _eval_const(node.args[0], env)
            shape = list(vals) if isinstance(vals, (list, tuple)) else [vals]
            if _is_valid_shape(shape):
                dt = _dtype_from_node(kw.get("dtype"))
                if dt is None and len(node.args) >= 2:
                    fv = _eval_const(node.args[1], env)
                    dt = "bool" if type(fv) is bool else ("i64" if type(fv) is int else "f32")
                dt = dt or "f32"
                return {"shape": [int(d) for d in shape], "dtype": dt, "range": [0, 2] if dt == "bool" else [0, 1]}
        elif short == "randint":
            pos = [_eval_const(a, env) for a in node.args]
            low, high, shape = 0, None, None
            if len(pos) >= 3 and type(pos[0]) is int and type(pos[1]) is int and isinstance(pos[2], (list, tuple)):
                low, high, shape = pos[0], pos[1], list(pos[2])
            elif len(pos) >= 2 and type(pos[0]) is int and isinstance(pos[1], (list, tuple)):
                high, shape = pos[0], list(pos[1])
            elif "size" in kw:
                sv = _eval_const(kw["size"], env)
                if isinstance(sv, (list, tuple)):
                    shape = list(sv)
                if len(pos) >= 2 and type(pos[0]) is int and type(pos[1]) is int:
                    low, high = pos[0], pos[1]
                elif len(pos) == 1 and type(pos[0]) is int:
                    high = pos[0]
            if shape and _is_valid_shape(shape):
                dt = _dtype_from_node(kw.get("dtype")) or "i64"
                if high is None or high <= low:
                    high = max(low + 2, 2)
                rng = [0, 2] if dt == "bool" else [int(low), int(high)]
                return {"shape": [int(d) for d in shape], "dtype": dt, "range": rng}
        elif short in ("zeros_like", "ones_like", "randn_like", "rand_like", "empty_like") and node.args:
            base = _eval_tensor_spec(node.args[0], env, tensor_env)
            if base:
                dt = _dtype_from_node(kw.get("dtype")) or base["dtype"]
                return {"shape": list(base["shape"]), "dtype": dt, "range": [0, 2] if dt == "bool" else list(base["range"])}
    return None


_LOSS_MAP = {
    "cross_entropy": "cross_entropy",
    "CrossEntropyLoss": "cross_entropy",
    "mse_loss": "mse",
    "MSELoss": "mse",
    "l1_loss": "l1",
    "L1Loss": "l1",
    "smooth_l1_loss": "smooth_l1",
    "SmoothL1Loss": "smooth_l1",
    "binary_cross_entropy_with_logits": "bce_with_logits",
    "BCEWithLogitsLoss": "bce_with_logits",
    "binary_cross_entropy": "bce",
    "BCELoss": "bce",
    "nll_loss": "nll",
    "NLLLoss": "nll",
}
_OPTIM_MAP = {
    "SGD": "sgd",
    "Adam": "adam",
    "AdamW": "adamw",
}
_SCHED_MAP = {
    "CosineAnnealingLR": "cosine",
    "LinearLR": "linear",
    "StepLR": "step",
    "ExponentialLR": "exponential",
    "ConstantLR": "constant",
    "OneCycleLR": "cosine",
}
_EXAMPLE_NAMES = {
    "example_inputs", "EXAMPLE_INPUTS", "sample_inputs", "SAMPLE_INPUTS",
    "dummy_inputs", "DUMMY_INPUTS", "test_inputs", "example_input", "sample_input",
}


def _extract_tensor_list(node: ast.AST, env: dict[str, object], tensor_env: dict[str, dict]) -> list[dict] | None:
    if isinstance(node, (ast.Tuple, ast.List)):
        specs = [_eval_tensor_spec(elt, env, tensor_env) for elt in node.elts]
        if specs and all(s is not None for s in specs):
            return [s for s in specs if s is not None]
        return None
    single = _eval_tensor_spec(node, env, tensor_env)
    return [single] if single is not None else None


def _scan_statements_for_signals(
    rel: str,
    stmts: list[ast.stmt],
    base_env: dict[str, object],
    modules_by_name: dict[str, dict],
    factories_by_name: dict[str, dict],
    dataclasses_by_name: dict[str, dict],
    signals: dict,
    *,
    is_top_level: bool = False,
    config_files: list[dict] | None = None,
    helper_configs: dict[str, list] | None = None,
    profile_probe=None,
    imports: dict[str, str] | None = None,
    module_to_rel: dict[str, str] | None = None,
) -> None:
    env = dict(base_env)
    tensor_env: dict[str, dict] = {}
    model_vars: dict[str, dict] = {}
    cfg_vars: dict[str, dict] = {}
    output_vars: dict[str, str] = {}  # var -> target model name
    file_vars: dict[str, str] = {}  # file handle var -> config rel path
    profile_probe, dataset_profiles = profile_probe or (None, None)
    data_values = {}

    config_by_rel: dict[str, dict] = {}
    config_by_name: dict[str, list[tuple[str, dict]]] = {}
    for cfg_item in (config_files or []):
        raw_cfg = cfg_item.get("raw")
        cfile = cfg_item.get("file")
        if isinstance(raw_cfg, dict) and isinstance(cfile, str):
            norm = cfile.replace("\\", "/").lstrip("./")
            config_by_rel[norm] = raw_cfg
            config_by_name.setdefault(Path(norm).name.lower(), []).append((norm, raw_cfg))

    def _match_config_rel(path_val: object) -> str | None:
        if not isinstance(path_val, str) or not path_val.strip():
            return None
        norm = path_val.strip().replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if norm in config_by_rel:
            return norm
        base_matches = config_by_name.get(Path(norm).name.lower(), [])
        if len(base_matches) == 1:
            return base_matches[0][0]
        return None

    def _bind_tensor_target(tgt: ast.AST, val: ast.AST) -> None:
        if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)):
            if len(tgt.elts) == len(val.elts):
                for t_elt, v_elt in zip(tgt.elts, val.elts):
                    _bind_tensor_target(t_elt, v_elt)
            return
        sp = _eval_tensor_spec(val, env, tensor_env)
        if isinstance(tgt, ast.Name):
            if sp is None:
                tensor_env.pop(tgt.id, None)
            else:
                tensor_env[tgt.id] = sp

    def _forget_data_aliases(name):
        if name in data_values:
            old = data_values[name]
            for alias in [k for k, v in data_values.items() if v is old]:
                data_values.pop(alias)

    def _forget_data_target(target):
        if isinstance(target, ast.Name):
            data_values.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                _forget_data_target(item)
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            for name in ast.walk(target.value):
                if isinstance(name, ast.Name):
                    _forget_data_aliases(name.id)

    def _visit_block(block: list[ast.stmt], profile_env=None, *, conditional=False) -> None:
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            # Recurse into control flow blocks while tracking assignments sequentially
            if isinstance(stmt, ast.If):
                previous = dict(data_values)
                _visit_block(stmt.body, conditional=True)
                when_true = dict(data_values)
                data_values.clear()
                data_values.update(previous)
                _visit_block(stmt.orelse, conditional=True)
                for name in tuple(data_values):
                    if data_values[name] is not when_true.get(name):
                        data_values.pop(name)
                continue
            if isinstance(stmt, ast.For):
                previous = dict(data_values)
                loop_env = None
                if profile_probe:
                    from .discovery_profiles import first_iteration
                    loop_env = first_iteration(stmt, env)
                _visit_block(stmt.body, loop_env, conditional=True)
                for name in tuple(data_values):
                    if data_values[name] is not previous.get(name):
                        data_values.pop(name)
                continue
            if isinstance(stmt, ast.With):
                for witem in stmt.items:
                    if isinstance(witem.optional_vars, ast.Name) and isinstance(witem.context_expr, ast.Call):
                        ce = witem.context_expr
                        cshort = _dotted(ce.func).rsplit(".", 1)[-1]
                        path_node = ce.args[0] if (cshort == "open" and ce.args) else (
                            ce.func.value.args[0]
                            if (cshort == "open" and isinstance(ce.func, ast.Attribute)
                                and isinstance(ce.func.value, ast.Call) and ce.func.value.args)
                            else None
                        )
                        if path_node is not None:
                            matched_rel = _match_config_rel(_eval_const(path_node, env))
                            if matched_rel is None and len(config_by_rel) == 1 and "config" in _dotted(path_node).lower():
                                matched_rel = next(iter(config_by_rel))
                            if matched_rel is not None:
                                file_vars[witem.optional_vars.id] = matched_rel
                _visit_block(stmt.body, conditional=conditional)
                continue
            if isinstance(stmt, ast.Try):
                _visit_block(stmt.body, conditional=True)
                continue

            # Extract argparse defaults
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "add_argument":
                    flag_name = None
                    for a in sub.args:
                        val = _eval_const(a, env)
                        if type(val) is str and val.startswith("--"):
                            flag_name = val.lstrip("-").replace("-", "_")
                            break
                    if flag_name:
                        for kw in sub.keywords:
                            if kw.arg == "default":
                                dval = _eval_const(kw.value, env)
                                if dval is not _UNKNOWN and _is_json_primitive(dval):
                                    signals["argparse_defaults"][flag_name] = _to_json_value(dval)
                                    for prefix in ("args", "opt", "opts", "cli_args", "parsed"):
                                        env[f"{prefix}.{flag_name}"] = dval

            # Propagate a config through one direct local helper call, e.g.
            # train(yaml.safe_load(stream)). Do not execute the loader or
            # merge conflicting/unknown call sites.
            if helper_configs is not None and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if isinstance(call.func, ast.Name) and call.func.id in helper_configs:
                    value = _UNKNOWN
                    if len(call.args) == 1 and not call.keywords:
                        arg = call.args[0]
                        if (isinstance(arg, ast.Call) and _dotted(arg.func) in ("yaml.safe_load", "json.load", "tomllib.load")
                                and len(arg.args) == 1 and not arg.keywords and isinstance(arg.args[0], ast.Name)):
                            value = config_by_rel.get(file_vars.get(arg.args[0].id), _UNKNOWN)
                        elif isinstance(arg, ast.Name):
                            value = env.get(arg.id, _UNKNOWN)
                    helper_configs[call.func.id].append(value)

            # Track assignments: constants, configs, models, tensors, example_inputs
            if isinstance(stmt, ast.Assign):
                val_node = stmt.value
                prior_models = {}
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        if tgt.id in model_vars:
                            prior_models[tgt.id] = model_vars[tgt.id]
                            model_vars[tgt.id] = {**model_vars[tgt.id], "constructor_resolved": False}
                        if profile_env and tgt.id in profile_env:
                            profile_env = {}
                for tgt in stmt.targets:
                    _eval_assign_value(tgt, val_node, env)
                    _bind_tensor_target(tgt, val_node)
                # Example inputs at module level
                if is_top_level:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in _EXAMPLE_NAMES:
                            specs = _extract_tensor_list(val_node, env, tensor_env)
                            if specs:
                                signals["example_inputs"].append({
                                    "file": rel,
                                    "line": stmt.lineno,
                                    "name": tgt.id,
                                    "inputs": specs,
                                })
                # Dataclass/config instance, YAML/JSON config load, or model instantiation
                if isinstance(val_node, ast.Call):
                    val_dotted = _dotted(val_node.func)
                    short = val_dotted.rsplit(".", 1)[-1]
                    # Bind YAML/JSON/TOML loaded config dicts (e.g. cfg = yaml.safe_load(fh))
                    if config_by_rel and (
                        short in ("safe_load", "load", "full_load")
                        or (len(config_by_rel) == 1 and "config" in short.lower() and short.lower().startswith(("load", "read", "parse")))
                    ):
                        rel_cfg = None
                        if val_node.args:
                            a0 = val_node.args[0]
                            if isinstance(a0, ast.Name) and a0.id in file_vars:
                                rel_cfg = file_vars[a0.id]
                            elif isinstance(a0, ast.Call) and _dotted(a0.func).rsplit(".", 1)[-1] == "open" and a0.args:
                                rel_cfg = _match_config_rel(_eval_const(a0.args[0], env))
                            else:
                                rel_cfg = _match_config_rel(_eval_const(a0, env))
                        if rel_cfg is None and len(config_by_rel) == 1 and any(tok in val_dotted.lower() for tok in ("yaml", "json", "toml", "config")):
                            rel_cfg = next(iter(config_by_rel))
                        if rel_cfg and rel_cfg in config_by_rel:
                            raw_cfg = config_by_rel[rel_cfg]
                            for tgt in stmt.targets:
                                if isinstance(tgt, ast.Name):
                                    env[tgt.id] = raw_cfg
                    # Preserve model variable across model = model.to(device) / FSDP(model) / DDP(model)
                    if isinstance(val_node.func, ast.Attribute) and val_node.func.attr in ("to", "eval", "train", "cuda", "cpu", "float", "double"):
                        if isinstance(val_node.func.value, ast.Name) and val_node.func.value.id in model_vars:
                            source = val_node.func.value.id
                            for tgt in stmt.targets:
                                if isinstance(tgt, ast.Name):
                                    model_vars[tgt.id] = prior_models.get(source, model_vars[source])
                    if short in ("FSDP", "FullyShardedDataParallel", "DDP", "DistributedDataParallel"):
                        inner_m = val_node.args[0] if val_node.args else next((kw.value for kw in val_node.keywords if kw.arg == "module"), None)
                        if isinstance(inner_m, ast.Name) and inner_m.id in model_vars:
                            for tgt in stmt.targets:
                                if isinstance(tgt, ast.Name):
                                    model_vars[tgt.id] = prior_models.get(inner_m.id, model_vars[inner_m.id])
                    # Unwrap .to(...)/.eval()/.train()/.cuda()/.cpu()/.float()
                    inner_call = val_node
                    while (isinstance(inner_call.func, ast.Attribute) and isinstance(inner_call.func.value, ast.Call)
                           and inner_call.func.attr in ("to", "eval", "train", "cuda", "cpu", "float", "double")):
                        inner_call = inner_call.func.value
                        short = _dotted(inner_call.func).rsplit(".", 1)[-1]
                    if short in dataclasses_by_name:
                        kw_vals = {}
                        for kw in inner_call.keywords:
                            if kw.arg:
                                v = _eval_const(kw.value, env)
                                if v is not _UNKNOWN and _is_json_primitive(v):
                                    kw_vals[kw.arg] = _to_json_value(v)
                        merged = dict(dataclasses_by_name[short]["fields"])
                        merged.update(kw_vals)
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                cfg_vars[tgt.id] = {
                                    "cls": short,
                                    "file": dataclasses_by_name[short]["file"],
                                    "module": dataclasses_by_name[short].get("module", ""),
                                    "kwargs": kw_vals,
                                    "fields": merged,
                                }
                                env[tgt.id] = merged
                                for fk, fv in merged.items():
                                    if fv is not None:
                                        env[f"{tgt.id}.{fk}"] = fv
                    elif short in factories_by_name or short in modules_by_name:
                        is_fac = short in factories_by_name
                        info_src = factories_by_name[short] if is_fac else modules_by_name[short]
                        name = _import_target(_dotted(inner_call.func), imports or {})
                        module, _, symbol = name.rpartition(".")
                        target_file = (module_to_rel or {}).get(module) if module else rel
                        direct_target = not conditional and (target_file, symbol) == (info_src["file"], short)
                        f_args = []
                        f_cfg = None
                        for a in inner_call.args:
                            if isinstance(a, ast.Name) and a.id in cfg_vars:
                                cv = cfg_vars[a.id]
                                f_cfg = {"class": cv["cls"], "kwargs": cv["kwargs"]}
                                if cv["file"] != info_src["file"] and cv["module"]:
                                    f_cfg["module"] = cv["module"]
                            else:
                                av = _eval_const(a, env)
                                if av is not _UNKNOWN and _is_json_primitive(av):
                                    f_args.append(_to_json_value(av))
                        f_kwargs = {}
                        for kw in inner_call.keywords:
                            if kw.arg:
                                if isinstance(kw.value, ast.Name) and kw.value.id in cfg_vars:
                                    cv = cfg_vars[kw.value.id]
                                    f_cfg = {"class": cv["cls"], "kwargs": cv["kwargs"], "as_kwarg": kw.arg}
                                    if cv["file"] != info_src["file"] and cv["module"]:
                                        f_cfg["module"] = cv["module"]
                                else:
                                    kv = _eval_const(kw.value, env)
                                    if kv is not _UNKNOWN and _is_json_primitive(kv):
                                        f_kwargs[kw.arg] = _to_json_value(kv)
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                mv_entry = {
                                    "target": short,
                                    "file": info_src["file"],
                                    "is_factory": is_fac,
                                    "direct_target": direct_target,
                                    "constructor_resolved": (len(f_args) + len(f_kwargs) + int(f_cfg is not None)
                                                             == len(inner_call.args) + len(inner_call.keywords)),
                                    "args": f_args,
                                    "kwargs": f_kwargs,
                                    "factory_config": f_cfg,
                                }
                                model_vars[tgt.id] = mv_entry
                                signals.setdefault("model_instantiations", []).append({
                                    "file": rel,
                                    "line": stmt.lineno,
                                    "target": short,
                                    "target_file": info_src["file"],
                                    "is_factory": is_fac,
                                    "factory_args": list(f_args),
                                    "factory_kwargs": dict(f_kwargs),
                                    "factory_config": dict(f_cfg) if f_cfg else None,
                                })
                    elif isinstance(val_node.func, ast.Name) and val_node.func.id in model_vars:
                        mv = model_vars[val_node.func.id]
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                output_vars[tgt.id] = mv["target"]
                            elif isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) >= 2:
                                signals["observed_outputs"].append({"target": mv["target"], "output_index": 0, "file": rel, "line": stmt.lineno})
                if dataset_profiles:
                    value = dataset_profiles.read(val_node, env, data_values)
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and value is not _UNKNOWN:
                            data_values[target.id] = value
                        else:
                            _forget_data_target(target)
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign, ast.Delete)):
                for target in stmt.targets if isinstance(stmt, ast.Delete) else [stmt.target]:
                    _forget_data_target(target)
                    if isinstance(target, ast.Name) and target.id in model_vars:
                        model_vars[target.id] = {**model_vars[target.id], "constructor_resolved": False}

            # Scan all calls inside stmt for model calls, losses, optimizers, schedulers, clip_grad, backward
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in output_vars:
                    kval = _eval_const(sub.slice, env)
                    if type(kval) is str:
                        signals["observed_outputs"].append({"target": output_vars[sub.value.id], "output_key": kval, "file": rel, "line": sub.lineno})
                    elif type(kval) is int and kval >= 0:
                        signals["observed_outputs"].append({"target": output_vars[sub.value.id], "output_index": kval, "file": rel, "line": sub.lineno})
                if not isinstance(sub, ast.Call):
                    continue
                dotted = _dotted(sub.func)
                short = dotted.rsplit(".", 1)[-1]
                if profile_probe and profile_env != {}:
                    profile_probe(sub, model_vars, env, profile_env, data_values)
                if data_values:
                    # A record passed to another function may escape.
                    args = [*sub.args, *(k.value for k in sub.keywords)]
                    if isinstance(sub.func, ast.Attribute):
                        args.append(sub.func.value)
                    for arg in args:
                        if isinstance(arg, ast.Name) and dataset_profiles.mutable(data_values.get(arg.id)):
                            _forget_data_aliases(arg.id)
                # Helpers such as evaluate(Model, batch, mask) are evidence for
                # an input binding, not proof that the helper calls forward.
                # Preserve argument order and require every tensor to resolve.
                if (len(signals["indirect_calls"]) < 32 and 2 <= len(sub.args) <= 9
                        and not sub.keywords and isinstance(sub.args[0], ast.Name)):
                    first = sub.args[0].id
                    target = model_vars.get(first, {}).get("target", first)
                    info = modules_by_name.get(target) or factories_by_name.get(target)
                    if info is not None:
                        inputs = [_eval_tensor_spec(a, env, tensor_env) for a in sub.args[1:]]
                        if all(inputs):
                            signals["indirect_calls"].append({
                                "target": target, "target_file": info["file"],
                                "helper": short, "inputs": inputs,
                                "names": [a.id if isinstance(a, ast.Name) else "" for a in sub.args[1:]],
                            })
                # Model invocation: model(x, mask) or model(x=..., mask=...)
                if isinstance(sub.func, ast.Name) and sub.func.id in model_vars:
                    mv = model_vars[sub.func.id]
                    target_mod = modules_by_name.get(mv["target"])
                    if target_mod is None and mv["target"] in factories_by_name:
                        ret_m = factories_by_name[mv["target"]].get("returns_module")
                        target_mod = modules_by_name.get(ret_m) if ret_m else None
                    specs: list[dict] | None = None
                    if not sub.keywords:
                        raw_specs = [_eval_tensor_spec(a, env, tensor_env) for a in sub.args]
                        if raw_specs and all(s is not None for s in raw_specs):
                            specs = [s for s in raw_specs if s is not None]
                    elif target_mod is not None:
                        fwd_args = list(target_mod.get("forward_args", []))
                        fwd_defaults = target_mod.get("forward_defaults", {})
                        pos_specs = [_eval_tensor_spec(a, env, tensor_env) for a in sub.args]
                        if all(s is not None for s in pos_specs):
                            slot_specs: dict[str, dict] = {}
                            for idx_a, sp in enumerate(pos_specs):
                                if idx_a < len(fwd_args) and sp is not None:
                                    slot_specs[fwd_args[idx_a]] = sp
                            kw_bad = False
                            for kw in sub.keywords:
                                if not kw.arg:
                                    kw_bad = True
                                    break
                                ksp = _eval_tensor_spec(kw.value, env, tensor_env)
                                if ksp is not None:
                                    slot_specs[kw.arg] = ksp
                                elif kw.arg not in fwd_defaults:
                                    kw_bad = True
                                    break
                            req_args = [a for a in fwd_args if a not in fwd_defaults]
                            if not kw_bad and slot_specs and all(a in slot_specs for a in req_args):
                                specs = [slot_specs[a] for a in fwd_args if a in slot_specs]
                    if specs:
                        signals["train_observations"].append({
                            "file": rel,
                            "line": sub.lineno,
                            "target": mv["target"],
                            "target_file": mv["file"],
                            "is_factory": mv["is_factory"],
                            "constructor_resolved": mv["constructor_resolved"] and mv["direct_target"],
                            "factory_args": mv["args"],
                            "factory_kwargs": mv["kwargs"],
                            "factory_config": mv["factory_config"],
                            "inputs": specs,
                        })
                # Loss detection
                if short in _LOSS_MAP:
                    loss_entry: dict = {"name": _LOSS_MAP[short], "file": rel, "line": sub.lineno}
                    for kw in sub.keywords:
                        if kw.arg in ("ignore_index", "label_smoothing"):
                            kv = _eval_const(kw.value, env)
                            if kv is not _UNKNOWN and _is_json_primitive(kv):
                                loss_entry[kw.arg] = kv
                    signals["losses"].append(loss_entry)
                # Optimizer detection
                if short in _OPTIM_MAP:
                    opt_entry: dict = {"name": _OPTIM_MAP[short], "file": rel, "line": sub.lineno}
                    # Positional lr is arg[1] if present
                    if len(sub.args) >= 2:
                        lr_v = _eval_const(sub.args[1], env)
                        if type(lr_v) in (int, float) and lr_v > 0:
                            opt_entry["lr"] = float(lr_v)
                    for kw in sub.keywords:
                        if kw.arg in ("lr", "momentum", "weight_decay", "eps", "dampening", "nesterov", "amsgrad", "maximize"):
                            kv = _eval_const(kw.value, env)
                            if kv is not _UNKNOWN and _is_json_primitive(kv):
                                opt_entry[kw.arg] = kv
                        elif kw.arg == "betas":
                            bv = _eval_const(kw.value, env)
                            if isinstance(bv, (list, tuple)) and len(bv) == 2 and all(type(x) in (int, float) for x in bv):
                                opt_entry["beta1"] = float(bv[0])
                                opt_entry["beta2"] = float(bv[1])
                    signals["optimizers"].append(opt_entry)
                # LR schedule detection
                if short in _SCHED_MAP:
                    sched_entry: dict = {"type": _SCHED_MAP[short], "class": short, "file": rel, "line": sub.lineno}
                    for kw in sub.keywords:
                        if kw.arg in ("T_max", "eta_min", "step_size", "gamma", "start_factor", "end_factor", "total_iters", "max_lr", "total_steps"):
                            kv = _eval_const(kw.value, env)
                            if kv is not _UNKNOWN and _is_json_primitive(kv):
                                sched_entry[kw.arg] = kv
                    if short == "CosineAnnealingLR" and len(sub.args) >= 2:
                        tmax = _eval_const(sub.args[1], env)
                        if type(tmax) is int:
                            sched_entry.setdefault("T_max", tmax)
                    if short == "StepLR" and len(sub.args) >= 2:
                        ss = _eval_const(sub.args[1], env)
                        if type(ss) is int:
                            sched_entry.setdefault("step_size", ss)
                    signals["lr_schedules"].append(sched_entry)
                # Gradient clipping
                if short == "clip_grad_norm_":
                    mn = None
                    if len(sub.args) >= 2:
                        mn = _eval_const(sub.args[1], env)
                    for kw in sub.keywords:
                        if kw.arg == "max_norm":
                            mn = _eval_const(kw.value, env)
                    if type(mn) in (int, float) and mn > 0:
                        signals["clip_grad_norm"] = float(mn)
                # Backward call indicates training script
                if isinstance(sub.func, ast.Attribute) and sub.func.attr == "backward":
                    signals["has_backward_call"] = True

    _visit_block(stmts)


_CUDA_GLOBAL_RE = re.compile(
    r"__global__\s+void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{",
    re.MULTILINE | re.DOTALL,
)
_PTX_ENTRY_RE = re.compile(r"\.(?:visible\s+)?\.entry\s+([A-Za-z_]\w*)")
_SCALAR_INT_NAMES = {
    "n", "numel", "size", "count", "length", "len", "total", "elems", "num_elems",
    "rows", "cols", "row", "col", "m", "k", "d", "dim", "width", "height", "stride",
    "batch", "seq", "hidden", "features", "channels", "num_rows", "num_cols",
}
_ROW_DIM_NAMES = {"rows", "m", "num_rows", "batch", "b", "nrows"}
_COL_DIM_NAMES = {"cols", "n", "k", "d", "dim", "width", "stride", "hidden", "features", "num_cols", "ncols"}
_OUTPUT_NAMES = {"out", "output", "y", "dst", "result", "res"}
_FLOAT_SCALAR_NAMES = {"eps", "epsilon", "scale", "alpha", "beta", "slope", "inv_sqrt_d"}


def _parse_cuda_params(param_blob: str) -> list[dict]:
    params: list[dict] = []
    for raw in param_blob.split(","):
        p = raw.strip()
        if not p or p == "void":
            continue
        is_ptr = "*" in p
        is_const = bool(re.search(r"\bconst\b", p))
        is_float = bool(re.search(r"\b(float|double|half|__half|bfloat16)\b", p)) and not is_ptr
        tokens = re.findall(r"[A-Za-z_]\w*", p)
        if not tokens:
            continue
        name = tokens[-1]
        params.append({
            "name": name,
            "raw": p,
            "is_ptr": is_ptr,
            "is_const": is_const,
            "is_float": is_float,
        })
    return params


def _parse_py_kernel_params(fn: ast.FunctionDef) -> list[dict]:
    params: list[dict] = []
    for arg in list(fn.args.posonlyargs) + list(fn.args.args):
        name = arg.arg
        low = name.lower()
        ann_node = arg.annotation
        if isinstance(ann_node, ast.Call):
            ann = _dotted(ann_node.func).lower()
        else:
            ann = _dotted(ann_node).lower() if ann_node else ""
        is_array_ann = any(t in ann for t in ("array", "ptr", "tensor", "buf"))
        is_float = (not is_array_ann) and (
            ann in ("f32", "f64", "f16", "bf16", "float", "float32", "float64")
            or (not ann and low in _FLOAT_SCALAR_NAMES)
        )
        is_scalar_int = (not is_array_ann) and (not is_float) and (
            ann in ("i32", "i64", "u32", "u64", "int", "int32", "int64")
            or (not ann and low in _SCALAR_INT_NAMES)
        )
        is_ptr = is_array_ann or (not is_float and not is_scalar_int)
        is_const = is_ptr and low not in _OUTPUT_NAMES
        params.append({
            "name": name,
            "raw": f"{name}: {ann}" if ann else name,
            "is_ptr": is_ptr,
            "is_const": is_const,
            "is_float": is_float,
        })
    return params


def _find_small_float_in_fn(fn: ast.FunctionDef) -> str:
    for node in ast.walk(fn):
        if isinstance(node, ast.Constant) and type(node.value) is float:
            if 0 < node.value <= 1e-3:
                return repr(node.value)
    return "1e-6"


def _infer_custom_op_entry(
    py_rel: str,
    py_fn: ast.FunctionDef,
    py_params: list[str],
    kernel: dict,
) -> dict:
    first_arg = py_params[0] if py_params else "x"
    k_params = kernel.get("params", [])
    py_param_set = set(py_params)
    used_py: list[str] = []
    inferred_args: list[str] = []
    scalar_ints: list[dict] = []

    # First identify scalar int parameters so we know 1D (numel) vs 2D (rows, cols)
    for kp in k_params:
        if not kp["is_ptr"] and not kp["is_float"]:
            scalar_ints.append(kp)

    # Identify output pointer
    out_param_name: str | None = None
    for kp in k_params:
        if kp["is_ptr"] and kp["name"].lower() in _OUTPUT_NAMES:
            out_param_name = kp["name"]
            break
    if out_param_name is None:
        for kp in k_params:
            if kp["is_ptr"] and not kp["is_const"] and kp["name"] not in py_param_set:
                out_param_name = kp["name"]
                break

    scalar_idx = 0
    for kp in k_params:
        pname = kp["name"]
        plow = pname.lower()
        if kp["is_ptr"]:
            if pname == out_param_name:
                inferred_args.append("out")
            elif pname in py_param_set and pname not in used_py:
                inferred_args.append(pname)
                used_py.append(pname)
            else:
                remaining = [p for p in py_params if p not in used_py]
                if remaining:
                    inferred_args.append(remaining[0])
                    used_py.append(remaining[0])
                else:
                    inferred_args.append("out")
        elif kp["is_float"]:
            if pname in py_param_set:
                inferred_args.append(pname)
            else:
                inferred_args.append(_find_small_float_in_fn(py_fn))
        else:
            if pname in py_param_set:
                inferred_args.append(pname)
            elif len(scalar_ints) == 1:
                if kernel.get("row_wise") and plow in _COL_DIM_NAMES:
                    inferred_args.append(f"{first_arg}.shape[1]")
                elif kernel.get("row_wise") and plow in _ROW_DIM_NAMES:
                    inferred_args.append(f"{first_arg}.shape[0]")
                else:
                    inferred_args.append(f"{first_arg}.numel()")
            elif len(scalar_ints) == 2:
                if plow in _ROW_DIM_NAMES or scalar_idx == 0:
                    inferred_args.append(f"{first_arg}.shape[0]")
                else:
                    inferred_args.append(f"{first_arg}.shape[1]")
            else:
                inferred_args.append(f"{first_arg}.shape[{min(scalar_idx, 1)}]")
            scalar_idx += 1

    entry: dict = {
        "replace": f"{py_rel}:{py_fn.name}",
        "kernel": f"{kernel['file']}:{kernel['name']}",
    }
    if inferred_args:
        entry["args"] = inferred_args
    if kernel.get("row_wise"):
        entry["grid"] = f"{first_arg}.shape[0]"
        if kernel.get("suggested_block"):
            entry["block"] = kernel["suggested_block"]
        if kernel.get("suggested_smem"):
            entry["smem"] = kernel["suggested_smem"]
    return entry


def pair_cuda_extension_wrappers(
    cuda_kernels: list[dict],
    units: dict[str, dict],
) -> list[dict]:
    """Pair PyTorch ``*_cuda`` / ``autograd.Function`` wrapper files with ``.cu`` kernel files."""
    if not cuda_kernels:
        return []
    by_cu_file: dict[str, dict] = {}
    for k in cuda_kernels:
        cfile = k["file"]
        entry = by_cu_file.setdefault(cfile, {
            "file": cfile,
            "stem": Path(cfile).stem.lower(),
            "parent": Path(cfile).parent.as_posix(),
            "kernels": [],
            "has_extern_c": bool(k.get("has_extern_c", False)),
        })
        if k["name"] not in entry["kernels"]:
            entry["kernels"].append(k["name"])
        if k.get("has_extern_c"):
            entry["has_extern_c"] = True

    def _stem_tokens(s: str) -> set[str]:
        clean = s.lower()
        for suf in ("_cuda", "_op", "_ops", "_kernel", "_kernels"):
            if clean.endswith(suf):
                clean = clean[:-len(suf)]
        return {tok for tok in clean.split("_") if tok and tok not in ("fused", "v2")}

    wrappers: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for rel, unit in sorted(units.items()):
        imports = unit.get("imports", {})
        tree = unit["tree"]
        cuda_imps = sorted({
            target.split(".")[0]
            for target in imports.values()
            if target.split(".")[0].endswith("_cuda")
        })
        ag_classes: list[str] = []
        wrapper_fns: list[str] = []
        ext_aliases = {alias for alias, target in imports.items() if target.split(".")[0].endswith("_cuda")}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and _is_autograd_function(node, imports):
                ag_classes.append(node.name)
            elif isinstance(node, ast.FunctionDef):
                called_ext = any(
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and (sub.func.value.id in ext_aliases or sub.func.value.id in ag_classes)
                    for sub in ast.walk(node)
                )
                if called_ext or (cuda_imps and ("_cuda" in rel or rel.startswith("kernels/")) and not node.name.startswith("_")):
                    wrapper_fns.append(node.name)
        if not cuda_imps and not (ag_classes and rel.startswith("kernels/")):
            continue

        py_parent = Path(rel).parent.as_posix()
        py_tokens = _stem_tokens(Path(rel).stem)
        matched_cu: dict | None = None
        for imp in cuda_imps:
            imp_base = imp[:-5].lower() if imp.lower().endswith("_cuda") else imp.lower()
            exact = next((cu for cu in by_cu_file.values() if cu["stem"] == imp_base), None)
            if exact is not None:
                matched_cu = exact
                break
        if matched_cu is None:
            scored: list[tuple[int, dict]] = []
            for cu in by_cu_file.values():
                overlap = len(py_tokens & _stem_tokens(cu["stem"]))
                same_dir = 1 if cu["parent"] == py_parent else 0
                if overlap > 0 or (same_dir and len([c for c in by_cu_file.values() if c["parent"] == py_parent]) == 1):
                    scored.append((overlap * 10 + same_dir, cu))
            if scored:
                scored.sort(key=lambda item: (-item[0], item[1]["file"]))
                matched_cu = scored[0][1]
        if matched_cu is None:
            continue
        pair_key = (rel, matched_cu["file"])
        if pair_key in seen:
            continue
        seen.add(pair_key)
        wrappers.append({
            "py_file": rel,
            "extension_import": cuda_imps[0] if cuda_imps else None,
            "autograd_classes": ag_classes,
            "wrapper_functions": wrapper_fns[:8],
            "cuda_file": matched_cu["file"],
            "cuda_kernels": matched_cu["kernels"],
            "has_extern_c": matched_cu["has_extern_c"],
        })
    return wrappers


def _extract_custom_kernels(
    root: Path,
    safe_files: list[tuple[Path, Path]],
    units: dict[str, dict],
    modules: list[dict],
) -> dict:
    kernels: list[dict] = []
    for full_path, rel_path in safe_files:
        rel = rel_path.as_posix()
        suf = rel_path.suffix.lower()
        if suf in _CUDA_SUFFIXES:
            text = _read_text_safe(full_path)
            if not text:
                continue
            has_extern_c = 'extern "C"' in text
            clean_text = re.sub(r"//[^\n]*", "", text)
            for m in _CUDA_GLOBAL_RE.finditer(clean_text):
                kname = m.group(1)
                kparams = _parse_cuda_params(m.group(2))
                body_snippet = clean_text[m.end():m.end() + 1200]
                flat_1d = bool(re.search(r"blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x", body_snippet))
                uses_block_row = bool(re.search(r"\bblockIdx\.x\b", body_snippet)) and not flat_1d
                kernels.append({
                    "file": rel,
                    "name": kname,
                    "kind": "cuda",
                    "params": kparams,
                    "row_wise": uses_block_row,
                    "suggested_block": 32 if uses_block_row else None,
                    "has_extern_c": has_extern_c,
                })
        elif suf == ".ptx":
            text = _read_text_safe(full_path)
            if not text:
                continue
            for m in _PTX_ENTRY_RE.finditer(text):
                kname = m.group(1)
                kernels.append({
                    "file": rel,
                    "name": kname,
                    "kind": "ptx",
                    "params": [],
                    "row_wise": False,
                })

    # Also scan Python files for @kernel functions
    for rel, unit in units.items():
        source_text = unit["text"]
        for node in unit["tree"].body:
            if not isinstance(node, ast.FunctionDef):
                continue
            is_oa_kernel = False
            for dec in node.decorator_list:
                d = _dotted(dec.func if isinstance(dec, ast.Call) else dec).rsplit(".", 1)[-1]
                if d == "kernel":
                    is_oa_kernel = True
            if is_oa_kernel:
                kparams = _parse_py_kernel_params(node)
                fn_src = ast.get_source_segment(source_text, node) or ""
                uses_flat = (
                    "global_id" in fn_src
                    or ("ctaid_x" in fn_src and "ntid_x" in fn_src)
                    or ("block_id" in fn_src and "block_dim" in fn_src and "thread_id" in fn_src)
                )
                uses_row = (
                    ("ctaid_x" in fn_src or "block_id" in fn_src or "program_id" in fn_src)
                    and not uses_flat
                )
                sblock = None
                if uses_row:
                    m_shared = re.search(r"shared_array\s*\([^,]+,\s*(\d+)\s*\)", fn_src)
                    if m_shared:
                        sblock = int(m_shared.group(1))
                    elif "tid_x" not in fn_src and "thread_id" not in fn_src:
                        sblock = 1
                    else:
                        sblock = 32
                kernels.append({
                    "file": rel,
                    "name": node.name,
                    "kind": "python",
                    "params": kparams,
                    "row_wise": uses_row,
                    "suggested_block": sblock,
                })

    # Collect plain (non-@custom_op, non-@kernel) Python functions called inside nn.Module.forward()
    called_by_module: set[str] = set()
    for mod in modules:
        called_by_module.update(mod.get("called_helpers", []))

    plain_funcs: list[tuple[str, ast.FunctionDef, list[str]]] = []
    for rel, unit in units.items():
        for node in unit["tree"].body:
            if not isinstance(node, ast.FunctionDef) or node.name not in called_by_module:
                continue
            decorated_custom = False
            for dec in node.decorator_list:
                d = _dotted(dec.func if isinstance(dec, ast.Call) else dec).rsplit(".", 1)[-1]
                if d in ("custom_op", "kernel"):
                    decorated_custom = True
            if decorated_custom:
                continue
            params, _ = _extract_func_params(node, {}, skip_self=False)
            plain_funcs.append((rel, node, params))

    kernels_by_name: dict[str, list[dict]] = {}
    for k in kernels:
        kernels_by_name.setdefault(k["name"], []).append(k)

    matches: list[dict] = []
    seen_replace: set[str] = set()
    for py_rel, py_fn, py_params in plain_funcs:
        candidates = kernels_by_name.get(py_fn.name) or kernels_by_name.get(f"{py_fn.name}_fwd") or []
        if not candidates:
            continue
        # Prefer CUDA/Python over PTX if multiple exist
        chosen = sorted(candidates, key=lambda k: {"cuda": 0, "python": 1, "ptx": 2}.get(k["kind"], 3))[0]
        entry = _infer_custom_op_entry(py_rel, py_fn, py_params, chosen)
        if entry["replace"] not in seen_replace:
            seen_replace.add(entry["replace"])
            matches.append(entry)

    cuda_ext_wrappers = pair_cuda_extension_wrappers(
        [k for k in kernels if k.get("kind") == "cuda"], units,
    )

    return {
        "kernels": [
            {"file": k["file"], "name": k["name"], "kind": k["kind"], "params": [p["name"] for p in k.get("params", [])]}
            for k in kernels
        ],
        "matched_custom_ops": matches,
        "cuda_extension_wrappers": cuda_ext_wrappers,
    }


def _slice_python_excerpt(text: str, max_bytes: int, key_spans: list[tuple[int, int]]) -> str:
    """Return full text if within ``max_bytes``, else Head + Symbol-Spans + Tail."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    lines = text.splitlines(keepends=True)
    n = len(lines)
    if n == 0:
        return ""
    line_bytes = [len(ln.encode("utf-8")) for ln in lines]

    head_budget = int(max_bytes * 0.35)
    tail_budget = int(max_bytes * 0.35)
    mid_budget = max(0, max_bytes - head_budget - tail_budget - 128)

    head_end = 0
    used = 0
    while head_end < n and used + line_bytes[head_end] <= head_budget:
        used += line_bytes[head_end]
        head_end += 1

    tail_start = n
    used = 0
    while tail_start > head_end and used + line_bytes[tail_start - 1] <= tail_budget:
        tail_start -= 1
        used += line_bytes[tail_start]

    intervals: list[tuple[int, int]] = []
    if head_end > 0:
        intervals.append((0, head_end))

    # Add key symbol spans in the middle region within mid_budget
    mid_used = 0
    for start_1, end_1 in sorted(key_spans):
        s = max(head_end, start_1 - 1)
        e = min(tail_start, end_1)
        if s >= e:
            continue
        span_bytes = sum(line_bytes[s:e])
        if mid_used + span_bytes <= mid_budget:
            intervals.append((s, e))
            mid_used += span_bytes
        elif mid_budget - mid_used > 200:
            # Take top lines of the symbol span (signature + key body)
            cur = s
            while cur < e and mid_used + line_bytes[cur] <= mid_budget:
                mid_used += line_bytes[cur]
                cur += 1
            if cur > s:
                intervals.append((s, cur))

    if tail_start < n:
        intervals.append((tail_start, n))

    # Merge overlapping/adjacent intervals
    intervals.sort()
    merged: list[tuple[int, int]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    chunks: list[str] = []
    prev_end = 0
    for s, e in merged:
        if s > prev_end:
            chunks.append(f"\n# ... [omitted {s - prev_end} lines] ...\n")
        chunks.append("".join(lines[s:e]))
        prev_end = e
    out = "".join(chunks)
    if len(out.encode("utf-8")) > max_bytes:
        out = out.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    return out


def _extract_unresolved_gaps(report: dict | None) -> list[str]:
    gaps: list[str] = []
    if not isinstance(report, dict):
        return ["missing_discovery_report"]
    if not report.get("model"):
        gaps.append("missing_model_config")
    for key in ("errors", "ambiguities", "missing", "warnings"):
        val = report.get(key)
        if isinstance(val, list):
            for item in val[:10]:
                if isinstance(item, str) and item not in gaps:
                    gaps.append(item)
                elif isinstance(item, dict) and item.get("message"):
                    msg = str(item["message"])
                    if msg not in gaps:
                        gaps.append(msg)
    sc = report.get("scaffolding") if isinstance(report.get("scaffolding"), dict) else {}
    if sc and not sc.get("ready"):
        if not sc.get("entrypoint"):
            gaps.append("unresolved_entrypoint")
        if not sc.get("factory"):
            gaps.append("unresolved_factory")
        if not sc.get("input_shapes"):
            gaps.append("unresolved_input_shapes")
    elif not report.get("model"):
        if not report.get("candidates"):
            gaps.append("no_deterministic_candidates")
        else:
            gaps.append("ambiguous_or_incomplete_candidates")
    return gaps


def _parse_config_files(safe_files: list[tuple[Path, Path]]) -> list[dict]:
    configs: list[dict] = []
    for full_path, rel_path in safe_files:
        rel = rel_path.as_posix()
        name = rel_path.name.lower()
        suf = rel_path.suffix.lower()
        if suf not in _CONFIG_SUFFIXES:
            continue
        if name in ("openassembler.toml", "pyproject.toml", "package.json", "package-lock.json", "tsconfig.json"):
            continue
        text = _read_text_safe(full_path, max_bytes=MAX_CONFIG_BYTES)
        if not text:
            continue
        parsed = None
        fmt = suf.lstrip(".")
        if suf == ".json":
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    parsed = obj
            except ValueError:
                continue
        elif suf in (".yaml", ".yml"):
            parsed = _parse_simple_yaml(text)
        elif suf == ".toml" and tomllib is not None:
            try:
                obj = tomllib.loads(text)
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                continue
        if isinstance(parsed, dict) and parsed:
            hparams = _flatten_config_hparams(parsed)
            raw_tree = _sanitize_config_tree(parsed)
            configs.append({
                "file": rel,
                "format": fmt,
                "hparams": hparams,
                "keys": sorted(str(k) for k in parsed.keys())[:40],
                **({"raw": raw_tree} if isinstance(raw_tree, dict) and raw_tree else {}),
            })
    return configs


def _collect_module_imports(tree: ast.Module, pkg: list[str] | None = None) -> dict[str, str]:
    """Collect module-scope imports including guarded top-level try/except and if/else imports."""
    imports: dict[str, str] = {}
    pkg_parts = list(pkg or [])

    def _visit_stmts(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, ast.Import):
                for item in node.names:
                    alias = item.asname or item.name.split(".")[0]
                    imports[alias] = item.name if item.asname else item.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                prefix = ".".join(pkg_parts[: max(0, len(pkg_parts) - node.level + 1)]) if node.level else ""
                origin = ".".join(p for p in (prefix, node.module) if p)
                for item in node.names:
                    if item.name != "*":
                        imports[item.asname or item.name] = f"{origin}.{item.name}" if origin else item.name
            elif isinstance(node, ast.Try):
                _visit_stmts(node.body)
                _visit_stmts(node.orelse)
                _visit_stmts(node.finalbody)
                for h in node.handlers:
                    _visit_stmts(h.body)
            elif isinstance(node, ast.If):
                _visit_stmts(node.body)
                _visit_stmts(node.orelse)

    _visit_stmts(tree.body)
    return imports


def build_repo_context(
    root: Path,
    files: list[Path] | None,
    report: dict | None,
    *,
    entrypoint: str | None = None,
    input_shapes: list[list[int]] | None = None,
    max_files: int = 12,
    max_bytes_per_file: int = 10000,
) -> dict:
    """Build a bounded, stdlib-only AST context summary for a repository."""
    root = Path(root).resolve()
    if files is None:
        raw_files: list[Path] = []
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                raw_files.append(p)
    else:
        raw_files = list(files)

    safe_files: list[tuple[Path, Path]] = []
    seen_rel: set[str] = set()
    for p in sorted(raw_files, key=lambda x: str(x)):
        rel = _is_safe_repo_file(root, Path(p))
        if rel is None:
            continue
        rel_str = rel.as_posix()
        if rel_str in seen_rel:
            continue
        seen_rel.add(rel_str)
        safe_files.append((root / rel, rel))

    repo_map: dict[str, list[str]] = {
        "python": [],
        "cuda": [],
        "ptx": [],
        "config": [],
        "docs": [],
    }
    for _, rel in safe_files:
        rel_str = rel.as_posix()
        suf = rel.suffix.lower()
        if suf == ".py":
            repo_map["python"].append(rel_str)
        elif suf in _CUDA_SUFFIXES:
            repo_map["cuda"].append(rel_str)
        elif suf == ".ptx":
            repo_map["ptx"].append(rel_str)
        elif suf in _CONFIG_SUFFIXES and rel.name.lower() != "openassembler.toml":
            repo_map["config"].append(rel_str)
        elif suf in _DOC_SUFFIXES:
            repo_map["docs"].append(rel_str)

    # Parse Python files
    units: dict[str, dict] = {}
    module_to_rel: dict[str, str] = {}
    for full_path, rel in safe_files:
        if rel.suffix.lower() != ".py":
            continue
        text = _read_text_safe(full_path)
        if text is None:
            continue
        try:
            tree = ast.parse(text, filename=rel.as_posix())
        except (SyntaxError, ValueError):
            continue
        rel_str = rel.as_posix()
        parts = list(rel.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts.pop()
        mod_name = ".".join(parts)
        if mod_name:
            module_to_rel[mod_name] = rel_str
            if parts and parts[0] == "src" and len(parts) > 1:
                module_to_rel[".".join(parts[1:])] = rel_str
        pkg = mod_name.split(".") if mod_name else []
        if rel.name != "__init__.py" and pkg:
            pkg = pkg[:-1]
        imports = _collect_module_imports(tree, pkg)
        units[rel_str] = {"tree": tree, "text": text, "module": mod_name, "imports": imports}

    # Pass 1 & 2: Extract constants per file (with tuple unpacking & cross-file propagation)
    file_envs: dict[str, dict[str, object]] = {rel: {} for rel in units}
    for _pass in range(2):
        for rel, unit in units.items():
            env = file_envs[rel]
            if _pass == 1:
                for alias, target in unit["imports"].items():
                    if target in module_to_rel:
                        src_env = file_envs.get(module_to_rel[target], {})
                        for k, v in src_env.items():
                            env.setdefault(f"{alias}.{k}", v)
                    elif "." in target:
                        mod_part, _, attr_part = target.rpartition(".")
                        if mod_part in module_to_rel:
                            src_env = file_envs.get(module_to_rel[mod_part], {})
                            if attr_part in src_env:
                                env.setdefault(alias, src_env[attr_part])
            for stmt in unit["tree"].body:
                if isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        _eval_assign_value(tgt, stmt.value, env)
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    _eval_assign_value(stmt.target, stmt.value, env)

    constants: dict[str, dict] = {}
    for rel, env in file_envs.items():
        clean: dict = {}
        for k, v in env.items():
            if "." not in k and _is_json_primitive(v):
                clean[k] = _to_json_value(v)
        if clean:
            constants[rel] = clean

    # Collect autograd.Function subclasses and all nn.Module class names (2 passes for inheritance)
    autograd_functions: list[dict] = []
    autograd_names: set[str] = set()
    all_module_names: set[str] = set()
    for _ in range(2):
        for rel, unit in units.items():
            for node in unit["tree"].body:
                if isinstance(node, ast.ClassDef):
                    if _is_autograd_function(node, unit["imports"]):
                        if node.name not in autograd_names:
                            autograd_names.add(node.name)
                            autograd_functions.append({"file": rel, "line": node.lineno, "name": node.name})
                    elif _is_nn_module(node, unit["imports"], all_module_names):
                        all_module_names.add(node.name)

    # Extract dataclasses/config classes
    dataclasses_list: list[dict] = []
    dataclasses_by_name: dict[str, dict] = {}
    for rel, unit in units.items():
        dcs = _extract_dataclasses(rel, unit["tree"], unit["imports"], file_envs[rel], all_module_names)
        for dc in dcs:
            dataclasses_list.append(dc)
            dataclasses_by_name[dc["name"]] = dc
    _resolve_dataclass_defaults(dataclasses_list, units, module_to_rel)

    # Extract top-level helper functions (for custom op matching & while-loop propagation)
    top_func_names: set[str] = set()
    helpers_by_file: dict[str, dict[str, bool]] = {}
    for rel, unit in units.items():
        helpers_by_file[rel] = {
            node.name: any(isinstance(sub, ast.While) for sub in ast.walk(node))
            for node in unit["tree"].body if isinstance(node, ast.FunctionDef)
        }
        top_func_names.update(helpers_by_file[rel])

    # Extract nn.Module metadata
    modules: list[dict] = []
    modules_by_name: dict[str, dict] = {}
    for rel, unit in units.items():
        local_helpers = helpers_by_file[rel]
        helpers_with_while = {name for name, has_while in local_helpers.items() if has_while}
        for alias, target in unit["imports"].items():
            module, _, name = target.rpartition(".")
            if alias not in local_helpers and helpers_by_file.get(module_to_rel.get(module), {}).get(name):
                helpers_with_while.add(alias)
        for node in unit["tree"].body:
            if isinstance(node, ast.ClassDef) and node.name in all_module_names:
                info = _analyze_module_class(
                    rel, node, unit["imports"], file_envs[rel],
                    all_module_names, autograd_names, dataclasses_by_name,
                    top_func_names, helpers_with_while,
                )
                modules.append(info)
                modules_by_name[info["name"]] = info

    composed_all: set[str] = set()
    for mod in modules:
        composed_all.update(mod["composed_children"])
    for mod in modules:
        mod["is_top_level"] = mod["name"] not in composed_all
        mod["is_primary_model"] = bool(mod["is_top_level"] and not mod.get("is_loss_module"))

    # Extract factories (including multi-statement & registry factories)
    factories: list[dict] = []
    factories_by_name: dict[str, dict] = {}
    for rel, unit in units.items():
        regs = _extract_registries(unit["tree"], all_module_names)
        facs = _extract_factories(rel, unit["tree"], file_envs[rel], all_module_names, dataclasses_by_name, regs)
        for f in facs:
            factories.append(f)
            factories_by_name[f["name"]] = f

    # Parse config files
    config_files = _parse_config_files(safe_files)

    # Extract training signals across all Python files
    training_signals: dict = {
        "example_inputs": [],
        "train_observations": [],
        "indirect_calls": [],
        "inference_profiles": [],
        "model_instantiations": [],
        "losses": [],
        "optimizers": [],
        "lr_schedules": [],
        "clip_grad_norm": None,
        "argparse_defaults": {},
        "observed_outputs": [],
        "has_backward_call": False,
        "autograd_functions": autograd_functions,
    }
    from .discovery_profiles import collect_profiles
    for rel, unit in units.items():
        env = file_envs[rel]
        profile_probe = collect_profiles(rel, units, module_to_rel, modules_by_name,
                                         training_signals["inference_profiles"])
        helper_configs = {fn.name: [] for fn in unit["tree"].body
                          if isinstance(fn, ast.FunctionDef) and len(fn.args.args) == 1
                          and not fn.args.posonlyargs and not fn.decorator_list}
        _scan_statements_for_signals(
            rel, unit["tree"].body, env, modules_by_name, factories_by_name,
            dataclasses_by_name, training_signals, is_top_level=True, config_files=config_files, helper_configs=helper_configs,
            profile_probe=profile_probe, imports=unit["imports"], module_to_rel=module_to_rel,
        )
        for node in unit["tree"].body:
            if isinstance(node, ast.FunctionDef):
                if node.name in _EXAMPLE_NAMES or node.name in ("get_example_inputs", "make_example_inputs"):
                    fenv = dict(env)
                    ftenv: dict[str, dict] = {}
                    for stmt in node.body:
                        if isinstance(stmt, ast.Assign):
                            _eval_assign_value(stmt.targets[0], stmt.value, fenv)
                            sp = _eval_tensor_spec(stmt.value, fenv, ftenv)
                            if sp:
                                for tgt in stmt.targets:
                                    if isinstance(tgt, ast.Name):
                                        ftenv[tgt.id] = sp
                        elif isinstance(stmt, ast.Return) and stmt.value is not None:
                            specs = _extract_tensor_list(stmt.value, fenv, ftenv)
                            if specs:
                                training_signals["example_inputs"].append({
                                    "file": rel, "line": stmt.lineno, "name": node.name, "inputs": specs,
                                })
                elif node.name not in factories_by_name:
                    local_env = dict(env)
                    for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                        local_env.pop(arg.arg, None)
                    configs = helper_configs.get(node.name)
                    if configs and isinstance(configs[0], dict) and all(c == configs[0] for c in configs):
                        local_env[node.args.args[0].arg] = configs[0]
                    _scan_statements_for_signals(
                        rel, node.body, local_env, modules_by_name, factories_by_name,
                        dataclasses_by_name, training_signals, is_top_level=False, config_files=config_files,
                        profile_probe=profile_probe, imports=unit["imports"], module_to_rel=module_to_rel,
                    )

    # Extract custom kernels & matched [[model.custom_ops]]
    custom_kernels = _extract_custom_kernels(root, safe_files, units, modules)

    # Rank and slice Python excerpts (Head + Tail + Symbol-Span)
    module_files = {m["file"] for m in modules}
    top_module_files = {m["file"] for m in modules if m["is_top_level"]}
    factory_files = {f["file"] for f in factories}
    example_files = {e["file"] for e in training_signals["example_inputs"]}
    obs_files = {o["file"] for o in training_signals["train_observations"]}
    dc_files = {d["file"] for d in dataclasses_list}

    def _file_priority(rel: str) -> tuple[int, str]:
        score = 0
        if entrypoint and rel == entrypoint:
            score -= 100
        if rel in factory_files:
            score -= 50
        if rel in top_module_files:
            score -= 40
        if rel in example_files:
            score -= 35
        if rel in module_files:
            score -= 25
        if rel in obs_files:
            score -= 20
        if rel in dc_files:
            score -= 15
        base = Path(rel).name.lower()
        if base in ("model.py", "models.py", "net.py", "network.py"):
            score -= 18
        elif base in ("train.py", "main.py", "run.py"):
            score -= 12
        elif base in ("config.py", "configs.py"):
            score -= 10
        if rel.startswith(("tests/", "test_")) or base.startswith("test_"):
            score += 40
        if rel.startswith(("kernels/", "launch/")):
            score += 20
        return (score, rel)

    ranked_py = sorted(units.keys(), key=_file_priority)[:max_files]
    python_excerpts: dict[str, str] = {}
    for rel in ranked_py:
        spans: list[tuple[int, int]] = []
        for m in modules:
            if m["file"] == rel:
                spans.append((m["line"], m["end_line"]))
        for f in factories:
            if f["file"] == rel:
                spans.append((f["line"], f["end_line"]))
        for d in dataclasses_list:
            if d["file"] == rel:
                spans.append((d["line"], d["end_line"]))
        for ex in training_signals["example_inputs"]:
            if ex["file"] == rel:
                spans.append((max(1, ex["line"] - 2), ex["line"] + 4))
        python_excerpts[rel] = _slice_python_excerpt(units[rel]["text"], max_bytes_per_file, spans)

    # Compute deterministic source digest
    h = hashlib.sha256()
    for full_path, rel in safe_files:
        rel_str = rel.as_posix()
        if rel_str in units or rel.suffix.lower() in (_CUDA_SUFFIXES | {".ptx"} | _CONFIG_SUFFIXES):
            h.update(rel_str.encode("utf-8"))
            h.update(b"\x00")
            try:
                h.update(full_path.read_bytes())
            except OSError:
                pass
            h.update(b"\x00")
    h.update(json.dumps({"entrypoint": entrypoint, "input_shapes": input_shapes}, sort_keys=True).encode("utf-8"))
    source_digest = h.hexdigest()

    return {
        "root": root.as_posix(),
        "repo_map": repo_map,
        "symbols": {
            "constants": constants,
            "modules": modules,
            "factories": factories,
            "dataclasses": dataclasses_list,
            "config_files": config_files,
            "training_signals": training_signals,
            "custom_kernels": custom_kernels,
        },
        "python_excerpts": python_excerpts,
        "unresolved_gaps": _extract_unresolved_gaps(report),
        "source_digest": source_digest,
    }
