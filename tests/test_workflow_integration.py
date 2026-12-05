"""Active repository bundling, security, lock, manifest, CLI, and REPL workflow contracts."""
from __future__ import annotations

import io
import json
import zipfile

import pytest

from openassembler import project
from openassembler.cli import main
from openassembler.torchfront.archive import unpack
from openassembler.torchfront.frontend import project_files, source_digest


@pytest.fixture
def model_repo(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    (root / "model.py").write_text("def create_model(): pass\n")
    (root / "openassembler.toml").write_text(
        '[model]\nentrypoint="model.py"\ninput_shapes=[[4, 8]]\n'
    )
    return root


def test_source_bundle_ignores_generated_output_and_caches(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    (root / "model.py").write_text("print('ok')\n")
    (root / "openassembler.toml").write_text(
        '[model]\nentrypoint="model.py"\ninput_shapes=[[4, 8]]\n'
    )
    output = root / "output"
    (output / ".build").mkdir(parents=True)
    (output / ".build" / "stale.ptx").write_text("stale")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "stale.pyc").write_bytes(b"stale")
    files = project_files(root, tmp_path / "other-output")
    assert sorted(files) == ["model.py", "openassembler.toml"]


def test_source_digest_is_order_independent_and_content_sensitive():
    first = {"train.py": b"print(1)", "requirements.txt": b"torch"}
    assert source_digest(first) == source_digest(dict(reversed(list(first.items()))))
    assert source_digest(first) != source_digest({**first, "train.py": b"print(2)"})


def test_archive_unpack_rejects_path_traversal(tmp_path):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("../outside.txt", "bad")
    with pytest.raises(ValueError, match="unsafe application archive member"):
        unpack(data.getvalue(), tmp_path / "source")
    assert not (tmp_path / "outside.txt").exists()


def test_archive_unpack_rejects_duplicate_paths(tmp_path):
    data = io.BytesIO()
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("src/main.py", "first")
            archive.writestr("src/main.py", "second")
    with pytest.raises(ValueError, match="unsafe application archive member"):
        unpack(data.getvalue(), tmp_path / "source")


def test_archive_unpack_rejects_normalized_path_aliases(tmp_path):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("src/main.py", "first")
        archive.writestr("src//main.py", "second")
    with pytest.raises(ValueError, match="unsafe application archive member"):
        unpack(data.getvalue(), tmp_path / "source")


def test_manifest_rejects_application_paths_that_escape_output(tmp_path):
    manifest = {
        "schema": 1,
        "root": str(tmp_path),
        "entries": [],
        "applications": [
            {
                "name": "unsafe",
                "source_bundle": "../source.zip",
                "cache": ".build/cache.zip",
                "report": ".build/report.json",
                "graphs": ".build/graphs.json",
                "config": "app.json",
                "compiled_by": "torch-inductor-triton",
                "runtime": {},
                "source_bundle_sha256": "0" * 64,
                "cache_sha256": "0" * 64,
                "entrypoint": "train.py",
                "args": [],
                "kernels": [],
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(project.ManifestError, match="invalid output artifact path"):
        project.load_manifest(tmp_path)


def test_file_inside_model_repo_still_uses_file_compilation(model_repo, monkeypatch):
    from openassembler import build

    called = []

    def compile_file(src, out, options, name):
        called.append(src)
        return build.CompileResult(0)

    monkeypatch.setattr(build, "compile_paths", compile_file)
    missing = model_repo / "missing.ptx"
    assert main(["compile", str(missing)]) == 0
    assert called == [missing]


def test_standalone_compile_accepts_shared_transport_flags(tmp_path, capsys):
    src = tmp_path / "k.ptx"
    src.write_text(".visible .entry k() { ret; }")
    assert main(["compile", str(src), "--build-backend", "modal", "--dry-run"]) == 0
    assert "bundle on modal" in capsys.readouterr().out


def test_output_writers_exclude_each_other_and_release_on_failure(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    with project.output_lock(first):
        with pytest.raises(project.ProjectError, match="another build"):
            with project.output_lock(first):
                pytest.fail("concurrent output writer acquired the lock")
        with project.output_lock(second):
            pass
    with pytest.raises(RuntimeError):
        with project.output_lock(first):
            raise RuntimeError("interrupted build")
    with project.output_lock(first):
        pass


def test_gemm_emit_obeys_the_output_writer_lock(tmp_path, capsys):
    args = ["gemm", "--m", "128", "--n", "128", "--k", "128", "--out-dir", str(tmp_path), "--emit-only"]
    with project.output_lock(tmp_path):
        assert main(args) == 1
        assert "another build" in capsys.readouterr().err
        assert not (tmp_path / ".build/generated/gemm.ptx").exists()
    assert main(args) == 0


def test_compile_does_not_replace_corrupt_manifest(tmp_path, capsys):
    src = tmp_path / "kernel.ptx"
    src.write_text(".version 8.7\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }")
    out = tmp_path / "output"
    out.mkdir()
    original = b"{invalid manifest"
    (out / "manifest.json").write_bytes(original)
    assert main(["compile", str(src), "--out-dir", str(out)]) == 1
    assert "corrupt" in capsys.readouterr().err
    assert (out / "manifest.json").read_bytes() == original


def test_repl_handles_bad_quoting_and_uses_the_shared_dispatcher(monkeypatch, capsys):
    from openassembler.ui import repl

    lines = iter(['compile "unclosed', "status", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    monkeypatch.setattr(repl, "_try_readline", lambda: None)
    calls = []
    monkeypatch.setattr(repl, "dispatch", lambda args: calls.append(args.cmd) or 0)
    assert repl.run() == 0
    assert calls == ["status"]
    assert "No closing quotation" in capsys.readouterr().err
