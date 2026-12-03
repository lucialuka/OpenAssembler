#!/usr/bin/env python3
"""Point the Homebrew formula at a new source commit so users can `openassembler update`.

    python tools/bump_formula.py --commit <sha>      # usually the new tip of main

Downloads GitHub's source archive for the commit, records its SHA-256, takes the
version from that commit's openassembler/__init__.py, and bumps `revision` when the
version is unchanged (Homebrew only offers an upgrade when version or revision
grows). It refuses to move the formula to a commit that does not descend from the
one it already pins. The GitHub workflow .github/workflows/homebrew-formula.yml
runs this on every push to main and commits the result.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMULA = ROOT / "Formula" / "openassembler.rb"
URL = re.compile(r'^(  url "https://github\.com/([^/]+/[^/]+)/archive/)([0-9a-f]{40})(\.tar\.gz")$', re.M)
SHA = re.compile(r'^(  sha256 ")([0-9a-f]{64})(")$', re.M)
VERSION = re.compile(r'^(  version ")([^"]+)(")$', re.M)
REVISION = re.compile(r'^  revision (\d+)\n', re.M)


def pinned(text: str) -> tuple[str, str]:
    match = URL.search(text)
    if not match:
        raise ValueError("formula has no GitHub archive url pinned to a commit")
    return match[2], match[3]


def rewrite(text: str, *, commit: str, sha256: str, version: str) -> str:
    """Return the formula text pinned to `commit`; unchanged if already pinned there."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("commit must be a full 40-hex SHA and sha256 a 64-hex digest")
    if pinned(text)[1] == commit:
        return text
    old_version = VERSION.search(text)[2]
    text = URL.sub(lambda m: m[1] + commit + m[4], text, count=1)
    text = SHA.sub(lambda m: m[1] + sha256 + m[3], text, count=1)   # the first sha256 belongs to url
    text = VERSION.sub(lambda m: m[1] + version + m[3], text, count=1)
    revision = REVISION.search(text)
    if version != old_version:
        return REVISION.sub("", text, count=1)
    if revision:
        return REVISION.sub(f"  revision {int(revision[1]) + 1}\n", text, count=1)
    return VERSION.sub(lambda m: m[0] + "\n  revision 1", text, count=1)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def version_at(commit: str) -> str:
    source = git("show", f"{commit}:openassembler/__init__.py")
    if source.returncode:
        raise SystemExit(f"cannot read openassembler/__init__.py at {commit}: {source.stderr.strip()}")
    return re.search(r'__version__ = "([^"]+)"', source.stdout)[1]


def archive_sha256(repo: str, commit: str) -> str:
    url = f"https://github.com/{repo}/archive/{commit}.tar.gz"
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--commit", required=True, help="full or abbreviated commit to publish")
    parser.add_argument("--sha256", help="archive digest (skips the download; for testing)")
    parser.add_argument("--formula", type=Path, default=FORMULA)
    args = parser.parse_args(argv)

    resolved = git("rev-parse", "--verify", f"{args.commit}^{{commit}}")
    if resolved.returncode:
        raise SystemExit(f"unknown commit {args.commit}")
    commit = resolved.stdout.strip()
    text = args.formula.read_text()
    repo, current = pinned(text)
    if current == commit:
        print(f"formula already pins {commit[:12]}")
        return 0
    if git("cat-file", "-e", f"{current}^{{commit}}").returncode == 0 and \
            git("merge-base", "--is-ancestor", current, commit).returncode:
        print(f"refusing to move the formula from {current[:12]} to {commit[:12]}: not a descendant")
        return 1
    sha256 = args.sha256 or archive_sha256(repo, commit)
    new = rewrite(text, commit=commit, sha256=sha256, version=version_at(commit))
    args.formula.write_text(new)
    print(f"formula now pins {commit[:12]} ({VERSION.search(new)[2]}"
          + (f", revision {REVISION.search(new)[1]}" if REVISION.search(new) else "") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
