"""Size and codec policy for verified native model build and replay artifacts."""

import hashlib
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from openassembler.torchfront.archive import MAX_FILES, pack, unpack

# Native weights alone can approach 1 GiB. Keep source and input archive
# admission unchanged. Direct and SSH workers still accept bounded ZIP payloads.
MAX_ARTIFACT_BYTES = 1280 * 2**20
TRANSFER_CHUNK_BYTES = 8 * 2**20
# Limit Progress updates even for slow downloads.
TRANSFER_PROGRESS_BYTES = 64 * 2**20


def pack_artifacts(files):
    return pack(files, max_bytes=MAX_ARTIFACT_BYTES, store_prefix="weights/")


def unpack_artifacts(blob, destination):
    return unpack(blob, destination, max_bytes=MAX_ARTIFACT_BYTES)


def write_artifacts(files: dict[str, Path], destination: Path) -> dict:
    """Package native files directly to disk and describe the bytes for transport."""
    if len(files) > MAX_FILES or sum(path.stat().st_size for path in files.values()) > MAX_ARTIFACT_BYTES:
        raise ValueError("native artifact bundle exceeds the 1280 MiB / 20000 file limit")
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
