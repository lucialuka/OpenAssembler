"""Size and codec policy for verified native model build and replay artifacts."""

import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from openassembler.torchfront.archive import MAX_FILES, pack, unpack

# Native weights alone can approach 1 GiB. Keep source and input archive
# admission unchanged. Direct and SSH workers still accept bounded ZIP payloads.
MAX_ARTIFACT_BYTES = 1280 * 2**20
TRANSFER_CHUNK_BYTES = 8 * 2**20
# Limit Progress updates even for slow downloads.
TRANSFER_PROGRESS_BYTES = 64 * 2**20
_WEIGHT_PATH = re.compile(r"weights/[0-9a-f]{64}\.bin")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _weight_hashes(values) -> dict[str, str]:
    if not isinstance(values, dict) or len(values) > MAX_FILES:
        return {}
    return {path: digest for path, digest in values.items()
            if isinstance(path, str) and _WEIGHT_PATH.fullmatch(path)
            and isinstance(digest, str) and _DIGEST.fullmatch(digest)}


def snapshot_weights(output: Path, snapshot: Path, source_digest: str) -> dict[str, str]:
    """Pin byte-checked weights from this source tree for a repeat build."""
    metadata = output / "model.json"
    manifest = output / "model-artifacts.json"
    try:
        if any(path.is_symlink() or path.stat().st_size > 8 * 2**20 for path in (metadata, manifest)):
            return {}
        data = json.loads(metadata.read_text())
        if not isinstance(data, dict) or data.get("source_digest") != source_digest:
            return {}
        inventory = json.loads(manifest.read_text())
        if not isinstance(inventory, dict) or inventory.get("schema") != 1 or (output / "weights").is_symlink():
            return {}
    except (OSError, ValueError):
        return {}

    found = {}
    remaining = MAX_ARTIFACT_BYTES
    for name, digest in _weight_hashes(inventory.get("files")).items():
        source = output / name
        if source.is_symlink() or not source.is_file():
            continue
        target = snapshot / name
        count = 0
        try:
            size = source.stat().st_size
            if not 0 < size <= remaining:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            checksum = hashlib.sha256()
            with source.open("rb") as src, target.open("xb") as dst:
                while chunk := src.read(min(1024 * 1024, size - count + 1)):
                    count += len(chunk)
                    if count > size:
                        break
                    dst.write(chunk)
                    checksum.update(chunk)
            if count == size and checksum.hexdigest() == digest:
                found[name] = digest
                remaining -= count
                continue
        except OSError:
            pass
        target.unlink(missing_ok=True)
    return found


def match_reusable_weights(output: Path, offered) -> dict[str, str]:
    """Match the client's verified files to the weights just built by the worker."""
    offered = _weight_hashes(offered)
    if not offered:
        return {}
    metadata_path = output / "weights.json"
    if not metadata_path.is_file():
        return {}
    metadata = json.loads(metadata_path.read_text())
    return {spec["path"]: spec["sha256"] for spec in metadata.values()
            if spec["path"] in offered and spec["sha256"] == offered[spec["path"]]}


def restore_reused_weights(staging: Path, snapshot: Path | None, offered: dict, reused) -> None:
    if not isinstance(reused, dict) or _weight_hashes(reused) != reused:
        raise ValueError("worker returned an invalid reused weight inventory")
    if not reused:
        return
    expected = match_reusable_weights(staging, offered)
    if snapshot is None or any(expected.get(name) != digest for name, digest in reused.items()):
        raise ValueError("worker reused a weight outside the verified local inventory")
    for name in reused:
        destination = staging / name
        if destination.exists():
            raise ValueError("worker transferred a weight it marked for reuse")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snapshot / name, destination)


def validate_artifact_size(files: dict[str, Path]) -> None:
    if len(files) > MAX_FILES or sum(path.stat().st_size for path in files.values()) > MAX_ARTIFACT_BYTES:
        raise ValueError("native artifact bundle exceeds the 1280 MiB / 20000 file limit")


def pack_artifacts(files):
    return pack(files, max_bytes=MAX_ARTIFACT_BYTES, store_prefix="weights/")


def unpack_artifacts(blob, destination):
    return unpack(blob, destination, max_bytes=MAX_ARTIFACT_BYTES)


def write_artifacts(files: dict[str, Path], destination: Path) -> dict:
    """Package native files directly to disk and describe the bytes for transport."""
    validate_artifact_size(files)
    with ZipFile(destination, "w") as zip_file:
        for name, path in sorted(files.items()):
            info = ZipInfo(name)
            info.compress_type = ZIP_STORED if name.startswith("weights/") else ZIP_DEFLATED
            with path.open("rb") as source, zip_file.open(info, "w") as member:
                shutil.copyfileobj(source, member, length=1024 * 1024)
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": destination.stat().st_size, "sha256": digest}


def receive_artifacts(chunks, destination: Path, metadata: dict, *, progress=None) -> None:
    """Receive one immutable ZIP. Detect omitted, duplicated and corrupted chunks."""
    size, digest = metadata.get("bytes"), metadata.get("sha256")
    # Zip central directory and local headers are in addition to the expanded size.
    if (type(size) is not int or not 0 < size <= MAX_ARTIFACT_BYTES + 16 * 2**20
            or not isinstance(digest, str) or len(digest) != 64):
        raise ValueError("invalid native artifact transfer metadata")
    checksum = hashlib.sha256()
    received = 0
    with destination.open("xb") as stream:
        try:
            for chunk in chunks:
                if (not isinstance(chunk, bytes) or not 0 < len(chunk) <= TRANSFER_CHUNK_BYTES
                        or received + len(chunk) > size):
                    raise ValueError("invalid native artifact transfer chunk")
                stream.write(chunk)
                checksum.update(chunk)
                received += len(chunk)
                if progress:
                    progress(received, size)
            if received != size or checksum.hexdigest() != digest:
                raise ValueError("native artifact transfer length or SHA-256 differs from the manifest")
        except BaseException:
            stream.close()
            destination.unlink(missing_ok=True)
            raise
