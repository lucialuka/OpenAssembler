"""Named batches preserve the public field layout through capture and reloading."""
import io
from pathlib import Path

import pytest

from openassembler.modelfront.discovery import config_text, discover_model
from openassembler.modelfront.example_batches import load_batches
from openassembler.modelfront.frontend import ModelError, load_config


SOURCE = """import torch
from dataclasses import dataclass

@dataclass
class Inputs:
    value: torch.Tensor
    bias: torch.Tensor
    allow: torch.Tensor
    unused: torch.Tensor

class Model(torch.nn.Module):
    def __init__(self, dim=3):
        super().__init__()
        self.linear = torch.nn.Linear(dim, 2)

    def forward(self, batch: Inputs):
        out = self.linear(torch.where(batch.allow, batch.value - batch.bias, batch.bias))
        return out, out.sum(-1)
"""

DELEGATED = SOURCE.replace("class Model(torch.nn.Module):", """class ProjectInputs(torch.nn.Module):
    def forward(self, record):
        return torch.where(record.allow, record.value, record.bias)

class Model(torch.nn.Module):""").replace(
    "self.linear =", "self.project = ProjectInputs()\n        self.linear =",
).replace("torch.where(batch.allow, batch.value - batch.bias, batch.bias)", "self.project(batch) - batch.bias")


def archive(**arrays):
    np = pytest.importorskip("numpy")
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def arrays():
    np = pytest.importorskip("numpy")
    return {"batch.value": np.arange(6, dtype="float32").reshape(2, 3),
            "batch.allow": np.array([[True, False, False]] * 2, dtype="bool"),
            "batch.bias": np.ones((2, 3), dtype="float32")}


@pytest.mark.parametrize("source", [SOURCE, DELEGATED], ids=["direct", "submodule"])
def test_record_discovery_fx_and_eager_preserve_order(tmp_path, source):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference
    from openassembler.modelfront.worker import _batch_inputs, _model

    (tmp_path / "network.py").write_text(source)
    batch = load_batches([archive(**arrays())])[0]
    config = load_config(tmp_path, example_batch=batch, overrides={"mode": "inference"})
    assert config["input_fields"] == ["allow", "bias", "value"]
    assert config["input_dtypes"] == ["bool", "f32", "f32"]
    model = _model(tmp_path, config)
    inputs = _batch_inputs(batch)
    plan = capture_model(model, inputs)
    assert [item["name"] for item in plan["inputs"]] == ["batch_allow", "batch_bias", "batch_value"]
    prepare(plan)
    expected = model(*inputs)
    reference = CPUReference(plan, extract_weights(model, plan)).forward(inputs)
    for name, eager in zip(plan["outputs"], expected, strict=True):
        torch.testing.assert_close(reference[name], eager)
    (tmp_path / "openassembler.toml").write_text(config_text(config))
    assert load_config(tmp_path)["input_fields"] == config["input_fields"]
    with pytest.raises(ModelError, match="fields disagree"):
        positional = load_batches([archive(**{f"input_{i}": v for i, v in enumerate(batch.inputs)})])[0]
        load_config(tmp_path, example_batch=positional)
    (tmp_path / "network.py").write_text(source.replace("batch.bias", "batch.unused"))
    with pytest.raises(ModelError, match="must match forward fields"):
        load_config(tmp_path)


@pytest.mark.parametrize("change", [
    ("batch.bias", "batch.unused"),
    ("return out, out.sum(-1)", "return out, self.helper(batch)"),
    ("batch.value - batch.bias", "getattr(batch, 'value') - batch.bias"),
    ("return out, out.sum(-1)", "batch.bias = out\n        return out"),
    ("    bias: torch.Tensor", "    bias: int"),
    ("def forward(self, batch: Inputs):", "def forward(self, batch: Inputs, *rest):"),
])
def test_record_layout_refuses_unknown_or_unproven_fields(tmp_path, change):
    (tmp_path / "network.py").write_text(SOURCE.replace(*change))
    batch = load_batches([archive(**arrays())])[0]
    with pytest.raises(ModelError, match="named batch fields"):
        load_config(tmp_path, example_batch=batch)


@pytest.mark.parametrize("change", [
    ("self.project = ProjectInputs()", "self.project = ProjectInputs()\n        self.project = ProjectInputs()"),
    ("record.value", "getattr(record, 'value')"),
    ("return torch.where(record.allow, record.value, record.bias)", "return record"),
])
def test_delegated_record_requires_a_unique_child_and_proven_reads(tmp_path, change):
    (tmp_path / "network.py").write_text(DELEGATED.replace(*change))
    batch = load_batches([archive(**arrays())])[0]
    with pytest.raises(ModelError, match="named batch fields"):
        load_config(tmp_path, example_batch=batch)


def test_named_batch_archives_require_the_same_fields():
    np = pytest.importorskip("numpy")
    batch = arrays()
    another = dict(batch)
    another["batch.other"] = another.pop("batch.bias")
    with pytest.raises(ValueError, match="same input fields"):
        load_batches([archive(**batch), archive(**another)])
    with pytest.raises(ValueError, match="consecutive input_0"):
        load_batches([archive(input_0=np.ones(2, dtype="float32"), **batch)])
    with pytest.raises(ValueError, match="consecutive input_0"):
        load_batches([archive(**{"batch.__dict__": batch["batch.value"]})])


def test_explicit_named_layout_allows_a_constructor_from_toml(tmp_path):
    source = SOURCE.replace("dim=3", "dim").replace("Linear(dim, 2)", "Linear(dim['width'], 2)")
    (tmp_path / "network.py").write_text(source)
    batch = load_batches([archive(**arrays())])[0]
    (tmp_path / "openassembler.toml").write_text(
        '[model]\nentrypoint="network.py"\nfactory="Model"\nfactory_args=[{width=3}]\n'
        'input_shapes=[[2,3],[2,3],[2,3]]\ninput_fields=["allow","bias","value"]\n'
        'input_dtypes=["bool","f32","f32"]\n')
    assert load_config(tmp_path, example_batch=batch)["factory_args"] == [{"width": 3}]


def test_pinned_record_vector_supports_scalar_reads_and_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.reference import CPUReference
    from openassembler.modelfront.worker import _model

    source = """import torch
from dataclasses import dataclass
@dataclass
class Inputs:
    value: torch.Tensor
    times: torch.Tensor

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(3, 2)

    def forward(self, batch: Inputs):
        step = float(batch.times[1] - batch.times[0])
        return self.projection(batch.value * step)
"""
    (tmp_path / "network.py").write_text(source)
    contract = tmp_path / "model.toml"
    configuration = {"entrypoint": "network.py", "factory": "Model", "mode": "inference",
                     "input_shapes": [[2, 3]], "input_fields": ["value"],
                     "record_constants": {"times": [0., 0.25, 1.]}}
    contract.write_text(config_text(configuration))
    batch = load_batches([archive(**{"batch.value": arrays()["batch.value"]})])[0]
    loaded = load_config(tmp_path, model_config=contract, example_batch=batch)
    assert loaded["record_constants"] == configuration["record_constants"]
    model = _model(tmp_path, loaded)
    inputs = [torch.from_numpy(batch.inputs[0].copy())]
    plan = capture_model(model, inputs)
    assert [row["name"] for row in plan["inputs"]] == ["batch_value"]
    got = CPUReference(plan, extract_weights(model, plan)).forward(inputs)
    torch.testing.assert_close(got[plan["outputs"][0]], model.inner.projection(inputs[0] * .25))
    contract.write_text(config_text({**configuration, "record_constants": {"value": [0.]}}))
    with pytest.raises(ModelError, match="fields absent from input_fields"):
        load_config(tmp_path, model_config=contract, example_batch=batch)
    contract.write_text(config_text({**configuration, "record_constants": {"unknown": [0.]}}))
    with pytest.raises(ModelError, match="match forward fields"):
        load_config(tmp_path, model_config=contract, example_batch=batch)


def test_record_and_trailing_tensors_bind_signature_order(tmp_path):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.reference import CPUReference
    from openassembler.modelfront.worker import _batch_inputs, _model

    (tmp_path / "net.py").write_text("""import torch
from dataclasses import dataclass
@dataclass
class Batch:
    signals: torch.Tensor
    order: torch.Tensor
    count: int

class Model(torch.nn.Module):
    def forward(self, batch: Batch, z: torch.Tensor, x: torch.Tensor):
        return batch.signals[batch.order] + z - batch.count * x
""")
    source = {"entrypoint": "net.py", "factory": "Model", "mode": "inference",
              "input_fields": ["signals"], "input_args": ["x", "z"],
              "input_shapes": [[3, 2], [2, 2], [2, 2]],
              "record_constants": {"order": {"dtype": "i64", "values": [2, 0]}, "count": 3}}
    contract = tmp_path / "contract.toml"
    contract.write_text(config_text(source))
    x = torch.tensor([[1., 2.], [3., 4.]])
    z = torch.tensor([[-7., -6.], [-5., -4.]])
    signals = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    batch = load_batches([archive(**{"arg.z": z.numpy(), "batch.signals": signals.numpy(), "arg.x": x.numpy()})])[0]
    config = load_config(tmp_path, model_config=contract, example_batch=batch)
    model = _model(tmp_path, config)
    inputs = _batch_inputs(batch)
    plan = capture_model(model, inputs)
    assert [row["name"] for row in plan["inputs"]] == ["batch_signals", "arg_x", "arg_z"]
    got = CPUReference(plan, extract_weights(model, plan)).forward(inputs)[plan["outputs"][0]]
    torch.testing.assert_close(got, signals[[2, 0]] + z - 3 * x)
    contract.write_text(config_text({k: v for k, v in source.items() if k != "input_shapes"}))
    assert load_config(tmp_path, model_config=contract, example_batch=batch)["input_shapes"] == source["input_shapes"]
    contract.write_text(config_text({**source, "record_constants": {**source["record_constants"], "count": [3.]}}))
    with pytest.raises(ModelError, match="match the forward signature"):
        load_config(tmp_path, model_config=contract, example_batch=batch)


@pytest.mark.parametrize("case,fields", [
    (11, ["delta_t", "dst", "nbr_dt", "nbr_mask", "nbr_nodes", "nbr_rels", "neg_dst", "rel", "src"]),
    (12, ["depth", "imu_delta_pose", "init_poses", "intrinsics", "rgb", "timestamps"]),
    (13, ["eeg", "eeg_cov", "fnirs", "fnirs_times"]),
    (14, None),
    (15, ["coupling_adj", "pauli_coeffs", "pauli_ops", "qubit_noise"]),
    (16, ["event_dt_ms", "event_types", "init_inventory", "lob_state", "signed_vol"]),
    (17, ["dem_geo", "hsi", "optical_valid", "sar_complex", "wavelengths_nm"]),
])
def test_unchanged_repositories_report_named_fields(case, fields):
    root = next((Path(__file__).resolve().parents[1] / "testcases").glob(f"{case:02d}_*"))
    report = discover_model(root)
    assert report["scaffolding"]["forward_interface"].get("input_fields") == fields
