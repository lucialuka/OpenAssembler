"""`openassembler update`: bring this installation to the latest published version.

Three installation kinds are recognized from where the package lives:

* Homebrew (``.../Cellar/openassembler/...``): refresh the tap, then upgrade the
  formula. The formula in this repository is re-pointed at every new ``main``
  commit by ``tools/bump_formula.py`` (run automatically on GitHub), so a push to
  ``main`` becomes an available Homebrew upgrade.
* A Git checkout (developers): fast-forward the current branch from its upstream,
  and reinstall the editable package only when ``pyproject.toml`` changed.
* Anything else (for example a plain ``pip install``): print the command to run.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORMULA = "lucialuka/openassembler/openassembler"
REPOSITORY = "https://github.com/lucialuka/OpenAssembler"


def install_kind(root: Path = ROOT) -> str:
    parts = root.resolve().parts
    if "Cellar" in parts and "openassembler" in parts[parts.index("Cellar"):]:
        return "homebrew"
    if (root / ".git").exists():
        return "git"
    return "other"


def _brew(root: Path) -> str | None:
    parts = root.resolve().parts
    prefix = Path(*parts[:parts.index("Cellar")])
    candidate = prefix / "bin" / "brew"
    return str(candidate) if candidate.is_file() else shutil.which("brew")


class Updater:
    def __init__(self, root: Path = ROOT, *, dry_run: bool = False, run=subprocess.run, out=print):
        self.root, self.dry_run, self._run, self.out = root, dry_run, run, out

    def call(self, argv, *, capture=False, mutating=True):
        """Run a command; in dry-run mode only print commands that change state."""
        if self.dry_run and mutating:
            self.out("would run: " + shlex.join(argv))
            return subprocess.CompletedProcess(argv, 0, "", "")
        return self._run(argv, cwd=self.root, text=True,
                         capture_output=capture, check=False)

    # -- Homebrew -----------------------------------------------------------
    def homebrew(self, check: bool) -> int:
        brew = _brew(self.root)
        if brew is None:
            self.out("error: this is a Homebrew installation but `brew` was not found on PATH")
            return 1
        # Refreshing taps is safe in every mode; it does not change the installation.
        if self.call([brew, "update", "--quiet"], mutating=False).returncode:
            self.out("error: `brew update` failed; check your network and try again")
            return 1
        outdated = self.call([brew, "outdated", "--quiet", FORMULA], capture=True, mutating=False)
        if not outdated.stdout.strip():
            self.out("OpenAssembler is up to date.")
            return 0
        if check:
            self.out(f"An update is available. Run `openassembler update` (or `brew upgrade {FORMULA}`).")
            return 0
        result = self.call([brew, "upgrade", FORMULA])
        if result.returncode == 0 and not self.dry_run:
            self.out("Updated. Restart `openassembler` to use the new version.")
        return result.returncode

    # -- Git checkout -------------------------------------------------------
    def git(self, check: bool) -> int:
        def git(*args, mutating=False):
            return self.call(["git", *args], capture=True, mutating=mutating)

        upstream = git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        if upstream.returncode:
            self.out("error: the current branch has no upstream; run `git branch --set-upstream-to origin/main` first")
            return 1
        upstream_name = upstream.stdout.strip()
        if git("fetch", "--quiet").returncode:
            self.out("error: `git fetch` failed; check your network and remote access")
            return 1
        counts = git("rev-list", "--left-right", "--count", "HEAD...@{u}").stdout.split()
        ahead, behind = (int(counts[0]), int(counts[1])) if len(counts) == 2 else (0, 0)
        if behind == 0:
            self.out(f"OpenAssembler is up to date with {upstream_name}"
                     + (f" ({ahead} local commit(s) not pushed)." if ahead else "."))
            return 0
        if check:
            self.out(f"{behind} new commit(s) on {upstream_name}. Run `openassembler update` to pull them.")
            return 0
        if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
            self.out("error: you have uncommitted changes; commit them or set them aside, then update again")
            return 1
        old = git("rev-parse", "HEAD").stdout.strip()
        if git("pull", "--ff-only", "--quiet", mutating=True).returncode:
            self.out(f"error: cannot fast-forward to {upstream_name} (your branch has diverged); "
                     "merge or rebase it yourself")
            return 1
        if self.dry_run:
            return 0
        new = git("rev-parse", "HEAD").stdout.strip()
        self.out(f"Updated {old[:12]} -> {new[:12]} from {upstream_name}.")
        if git("diff", "--quiet", old, new, "--", "pyproject.toml").returncode:
            return self.reinstall()
        return 0

    def reinstall(self) -> int:
        """Packaging metadata changed: refresh the editable install."""
        argv = [sys.executable, "-m", "pip", "install", "--quiet", "-e", str(self.root)]
        if self._run([sys.executable, "-m", "pip", "--version"], capture_output=True,
                     text=True, check=False).returncode and shutil.which("uv"):
            argv = ["uv", "pip", "install", "--quiet", "--python", sys.executable, "-e", str(self.root)]
        self.out("pyproject.toml changed; reinstalling: " + shlex.join(argv))
        return self.call(argv).returncode

    def update(self, check: bool = False) -> int:
        kind = install_kind(self.root)
        if kind == "homebrew":
            return self.homebrew(check)
        if kind == "git":
            return self.git(check)
        self.out("This installation is not managed by Homebrew or Git. Update it with:\n"
                 f"  {sys.executable} -m pip install --upgrade 'git+{REPOSITORY}'\n"
                 "or switch to Homebrew (see docs/guides/GETTING_STARTED.md).")
        return 1


def cmd_update(a) -> int:
    return Updater(dry_run=a.dry_run).update(check=a.check)
