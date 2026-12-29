"""`openassembler update` and the Homebrew formula bump used to publish updates."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

from openassembler import update
from openassembler.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bump_formula", ROOT / "tools/bump_formula.py")
bump = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bump)


class FakeRun:
    """Answer commands from a table keyed by their leading words; record every call."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        for prefix, (code, out) in self.answers.items():
            if tuple(argv[:len(prefix)]) == prefix:
                return subprocess.CompletedProcess(argv, code, out, "")
        return subprocess.CompletedProcess(argv, 0, "", "")


def updater(tmp_path, answers, *, dry_run=False):
    lines = []
    run = FakeRun(answers)
    return update.Updater(tmp_path, dry_run=dry_run, run=run, out=lines.append), run, lines


def git_checkout(tmp_path):
    (tmp_path / ".git").mkdir()
    return tmp_path


def test_install_kind(tmp_path):
    cellar = tmp_path / "Cellar/openassembler/0.3.1_2/libexec"
    cellar.mkdir(parents=True)
    assert update.install_kind(cellar) == "homebrew"
    (tmp_path / "src").mkdir()
    assert update.install_kind(git_checkout(tmp_path / "src")) == "git"
    plain = tmp_path / "site-packages"
    plain.mkdir()
    assert update.install_kind(plain) == "other"


def test_update_is_a_documented_cli_command():
    args = build_parser().parse_args(["update", "--check", "--dry-run"])
    assert args.check and args.dry_run


def test_git_up_to_date(tmp_path):
    up, run, out = updater(git_checkout(tmp_path), {("git", "rev-parse", "--abbrev-ref"): (0, "origin/main\n"),
                                                     ("git", "rev-list"): (0, "0\t0\n")})
    assert up.update() == 0
    assert out == ["OpenAssembler is up to date with origin/main."]
    assert ["git", "pull", "--ff-only", "--quiet"] not in run.calls


def test_git_check_reports_without_pulling(tmp_path):
    up, run, out = updater(git_checkout(tmp_path), {("git", "rev-parse", "--abbrev-ref"): (0, "origin/main\n"),
                                                     ("git", "rev-list"): (0, "0\t3\n")})
    assert up.update(check=True) == 0
    assert "3 new commit(s)" in out[0]
    assert not any(call[:2] == ["git", "pull"] for call in run.calls)


def test_git_pull_and_reinstall_only_when_packaging_changes(tmp_path):
    answers = {("git", "rev-parse", "--abbrev-ref"): (0, "origin/main\n"), ("git", "rev-list"): (0, "0\t2\n"),
               ("git", "rev-parse", "HEAD"): (0, "a" * 40 + "\n"), ("git", "diff", "--quiet"): (0, "")}
    up, run, out = updater(git_checkout(tmp_path), answers)
    assert up.update() == 0
    assert ["git", "pull", "--ff-only", "--quiet"] in run.calls
    assert not any("install" in call for call in run.calls)

    answers[("git", "diff", "--quiet")] = (1, "")
    (tmp_path / "x").mkdir()
    up, run, out = updater(git_checkout(tmp_path / "x"), answers)
    assert up.update() == 0
    assert any("install" in call and "-e" in call for call in run.calls)


@pytest.mark.parametrize("answers,message", [
    ({("git", "rev-parse", "--abbrev-ref"): (1, "")}, "no upstream"),
    ({("git", "rev-parse", "--abbrev-ref"): (0, "origin/main\n"), ("git", "rev-list"): (0, "0\t1\n"),
      ("git", "status"): (0, " M file.py\n")}, "uncommitted changes"),
    ({("git", "rev-parse", "--abbrev-ref"): (0, "origin/main\n"), ("git", "rev-list"): (0, "2\t1\n"),
      ("git", "pull"): (1, "")}, "diverged"),
])
def test_git_refusals(tmp_path, answers, message):
    up, run, out = updater(git_checkout(tmp_path), answers)
    assert up.update() == 1
    assert message in out[-1]


def test_git_dry_run_changes_nothing(tmp_path):
    up, run, out = updater(git_checkout(tmp_path), {("git", "rev-parse", "--abbrev-ref"): (0, "origin/main\n"),
                                                     ("git", "rev-list"): (0, "0\t1\n")}, dry_run=True)
    assert up.update() == 0
    assert out[-1] == "would run: git pull --ff-only --quiet"
    assert not any(call[:2] == ["git", "pull"] for call in run.calls)


def homebrew_root(tmp_path):
    root = tmp_path / "Cellar/openassembler/0.3.1_2/libexec"
    root.mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/brew").write_text("")
    return root, str(tmp_path / "bin/brew")


def test_homebrew_upgrade_only_when_outdated(tmp_path):
    root, brew = homebrew_root(tmp_path)
    listed = {(brew, "list", "--formula", "--full-name"): (0, update.TAP_FORMULA + "\n")}
    up, run, out = updater(root, {**listed, (brew, "outdated"): (0, "")})
    assert up.update() == 0 and out == ["OpenAssembler is up to date."]
    assert [brew, "update", "--quiet"] in run.calls
    assert not any(call[1:2] == ["upgrade"] for call in run.calls)

    up, run, out = updater(root, {**listed, (brew, "outdated"): (0, "openassembler\n")})
    assert up.update(check=True) == 0 and "update is available" in out[0]
    assert update.TAP_FORMULA in out[0]
    assert not any(call[1:2] == ["upgrade"] for call in run.calls)
    assert up.update() == 0
    assert [brew, "upgrade", update.TAP_FORMULA] in run.calls


def test_homebrew_core_upgrade_uses_unqualified_formula(tmp_path):
    root, brew = homebrew_root(tmp_path)
    up, run, out = updater(root, {
        (brew, "list", "--formula", "--full-name"): (0, "openassembler\n"),
        (brew, "outdated"): (0, "openassembler\n"),
    })
    assert up.update() == 0
    assert [brew, "upgrade", update.CORE_FORMULA] in run.calls
    assert [brew, "upgrade", update.TAP_FORMULA] not in run.calls


def test_homebrew_formula_falls_back_to_info_json(tmp_path):
    root, brew = homebrew_root(tmp_path)
    payload = '{"formulae":[{"tap":"homebrew/core","full_name":"openassembler"}]}'
    up, run, out = updater(root, {
        (brew, "list", "--formula", "--full-name"): (0, ""),
        (brew, "info", "--json=v2", "--installed", "openassembler"): (0, payload),
        (brew, "outdated"): (0, "openassembler\n"),
    })
    assert up.update() == 0
    assert [brew, "upgrade", "openassembler"] in run.calls


def test_unmanaged_install_prints_instructions(tmp_path):
    up, run, out = updater(tmp_path, {})
    assert up.update() == 1
    assert "pip install --upgrade" in out[0] and run.calls == []


FORMULA = '''class Openassembler < Formula
  url "https://github.com/lucialuka/OpenAssembler/archive/{commit}.tar.gz"
  sha256 "{sha}"
  version "0.3.1"
{revision}  license "Apache-2.0"
  resource "x" do
    url "https://example.com/x.tar.gz"
    sha256 "{other}"
  end
end
'''


def formula(commit="1" * 40, revision="  revision 1\n"):
    return FORMULA.format(commit=commit, sha="2" * 64, revision=revision, other="3" * 64)


def test_bump_increments_revision_and_keeps_resources():
    new = bump.rewrite(formula(), commit="4" * 40, sha256="5" * 64, version="0.3.1")
    assert 'archive/' + "4" * 40 in new and '  sha256 "' + "5" * 64 in new
    assert "  revision 2\n" in new and "3" * 64 in new


def test_bump_adds_revision_or_resets_it_for_a_new_version():
    assert "  revision 1\n" in bump.rewrite(formula(revision=""), commit="4" * 40, sha256="5" * 64, version="0.3.1")
    new = bump.rewrite(formula(), commit="4" * 40, sha256="5" * 64, version="1.0.0")
    assert '  version "1.0.0"' in new and "revision" not in new


def test_bump_is_idempotent_and_validates_inputs():
    text = formula()
    assert bump.rewrite(text, commit="1" * 40, sha256="5" * 64, version="0.3.1") == text
    with pytest.raises(ValueError):
        bump.rewrite(text, commit="abc", sha256="5" * 64, version="0.3.1")


def test_real_formula_is_bumpable():
    repo, commit = bump.pinned((ROOT / "Formula/openassembler.rb").read_text())
    assert repo == "lucialuka/OpenAssembler" and len(commit) == 40
