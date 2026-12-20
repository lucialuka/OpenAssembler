"""Regression coverage for alternate forward methods and native weight archives."""
import hashlib
import io
import json
import zipfile

import pytest

from openassembler.modelfront import artifact_archive
from openassembler.torchfront.archive import pack, unpack


def test_native_weight_archives_preserve_source_limits_and_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_archive, "MAX_ARTIFACT_BYTES", 128)
    files = {"weights/w.bin": bytes(range(60)), "plan.json": b"{}"}
    with pytest.raises(ValueError, match="file limit"):
        pack(files, max_bytes=32)
    encoded = artifact_archive.pack_artifacts(files)
    assert encoded == artifact_archive.pack_artifacts(dict(reversed(list(files.items()))))
    with zipfile.ZipFile(io.BytesIO(encoded)) as archive:
        assert archive.getinfo("weights/w.bin").compress_type == zipfile.ZIP_STORED
        assert archive.getinfo("plan.json").compress_type == zipfile.ZIP_DEFLATED
    with pytest.raises(ValueError, match="size limit"):
        unpack(encoded, tmp_path, max_bytes=32)
    artifact_archive.unpack_artifacts(encoded, tmp_path)
    assert {name: (tmp_path / name).read_bytes() for name in files} == files


def test_alternate_forward_from_static_capture_to_reference(tmp_path):
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.discovery import config_text
    from openassembler.modelfront.frontend import ModelError, load_config
    from openassembler.modelfront.graph import capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.reference import CPUReference
    from openassembler.modelfront.worker import _capture_method, _model

    (tmp_path / "network.py").write_text(
        "import torch\nclass Net(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.proj = torch.nn.Linear(3, 2)\n"
        "    def forward_data(self, x, temperature=2.0):\n"
        "        return self.proj(x) / temperature\n"
    )
    config = load_config(tmp_path, input_shapes=[[2, 3]], overrides={"forward_method": "forward_data"})
    assert config["forward_method"] == "forward_data"
    model = _model(tmp_path, config)
    x = torch.ones(2, 3)
    plan = capture_model(model, (x,), forward_method=_capture_method(config))
    prepare(plan)
    ref = CPUReference(plan, extract_weights(model, plan)).forward((x,))
    torch.testing.assert_close(model.forward_data(x), ref[plan["outputs"][0]])
    (tmp_path / "openassembler.toml").write_text(config_text(config))
    assert load_config(tmp_path)["forward_method"] == "forward_data"
    with pytest.raises(ModelError, match="public method"):
        load_config(tmp_path, overrides={"forward_method": "__init__"})
    with pytest.raises(ValueError, match="public instance method"):
        _model(tmp_path, dict(config, forward_method="missing"))


@pytest.mark.parametrize("what", ["complete", "short", "wrong order", "too long"])
def test_streamed_bundle_checks_sha256_before_publication(tmp_path, what):
    paths = {"plan.json": tmp_path / "plan.json"}
    paths["plan.json"].write_text("{}")
    metadata = artifact_archive.write_artifacts(paths, tmp_path / "whole.zip")
    payload = (tmp_path / "whole.zip").read_bytes()
    first, second = payload[:20], payload[20:]
    chunks = {"complete": [first, second], "short": [second],
              "wrong order": [second, first], "too long": [first, second, first]}[what]
    destination = tmp_path / "transferred.zip"
    if what != "complete":
        with pytest.raises(ValueError, match="transfer"):
            artifact_archive.receive_artifacts(iter(chunks), destination, metadata)
        assert not destination.exists()
    else:
        artifact_archive.receive_artifacts(iter(chunks), destination, metadata)
        artifact_archive.unpack_artifacts(destination, tmp_path / "out")
        assert (tmp_path / "out" / "plan.json").read_text() == "{}"


def test_repeat_build_reuses_only_snapshotted_matching_weights(tmp_path):
    output, snapshot, staging = (tmp_path / name for name in ("previous", "snapshot", "staging"))
    (output / "weights").mkdir(parents=True)
    weight = "weights/" + "a" * 64 + ".bin"
    other = "weights/" + "b" * 64 + ".bin"
    content = b"original"
    digest = hashlib.sha256(content).hexdigest()
    (output / weight).write_bytes(content)
    (output / other).write_bytes(b"changed before snapshot")
    (output / "model.json").write_text(json.dumps({"source_digest": "same-source"}))
    (output / "model-artifacts.json").write_text(json.dumps({"schema": 1, "files": {weight: digest, other: digest}}))
    assert artifact_archive.snapshot_weights(output, snapshot, "other-source") == {}
    available = artifact_archive.snapshot_weights(output, snapshot, "same-source")
    assert available == {weight: digest}
    (output / weight).write_bytes(b"changed while the worker runs")

    weights = {"p": {"path": weight, "sha256": digest}, "q": {"path": other, "sha256": digest}}
    encoded = artifact_archive.pack_artifacts({"weights.json": json.dumps(weights).encode(), other: content})
    artifact_archive.unpack_artifacts(encoded, staging)
    reused = artifact_archive.match_reusable_weights(staging, available)
    assert reused == {weight: digest}
    artifact_archive.restore_reused_weights(staging, snapshot, available, reused)
    assert (staging / weight).read_bytes() == content
    with pytest.raises(ValueError, match="marked for reuse"):
        artifact_archive.restore_reused_weights(staging, snapshot, available, reused)
    with pytest.raises(ValueError, match="outside the verified local inventory"):
        artifact_archive.restore_reused_weights(staging, snapshot, available, {other: digest})
    with pytest.raises(ValueError, match="invalid reused weight inventory"):
        artifact_archive.restore_reused_weights(staging, snapshot, available, {"../outside.bin": digest})
