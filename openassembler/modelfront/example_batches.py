"""Read positional model inputs and optional training targets from NumPy archives."""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING
import zipfile

from openassembler.torchfront.archive import MAX_BYTES, MAX_FILES

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True)
class ExampleBatch:
    inputs: tuple[ndarray, ...]
    target: ndarray | None

    @property
    def shapes(self) -> list[list[int]]:
        return [list(value.shape) for value in self.inputs]

    @property
    def dtypes(self) -> list[str]:
        names = {"float32": "f32", "int64": "i64", "bool": "bool"}
        return [names[value.dtype.name] for value in self.inputs]


def read_archives(paths) -> list[bytes]:
    remaining = MAX_BYTES
    archives = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"example batch is not a file: {path}")
        with path.open("rb") as stream:
            if path.stat().st_size > remaining:
                raise ValueError("example batch files exceed the 256 MiB combined size limit")
            contents = stream.read(remaining + 1)
        remaining -= len(contents)
        if remaining < 0:
            raise ValueError("example batch files exceed the 256 MiB combined size limit")
        archives.append(contents)
    return archives


def load_batches(archives: list[bytes]) -> list[ExampleBatch]:
    if not archives:
        return []
    try:
        import numpy as np
    except ImportError:
        raise ValueError("example batch archives require NumPy in the OpenAssembler environment") from None

    remaining = MAX_BYTES
    batches = []
    for index, contents in enumerate(archives, 1):
        try:
            # Validate real NPY members before decoding any arrays. No object
            # pickles or repository code are needed to read a batch.
            with zipfile.ZipFile(io.BytesIO(contents)) as archive:
                members = archive.infolist()
                remaining -= sum(item.file_size for item in members)
                if len(members) > MAX_FILES or remaining < 0:
                    raise ValueError("expanded batches exceed the archive size or member limit")
                names = {item.filename for item in members}
                inputs = [name for name in names if re.fullmatch(r"input_(0|[1-9][0-9]*)\.npy", name)]
                ordered = [f"input_{i}.npy" for i in range(len(inputs))]
                if (not ordered or set(ordered) != set(inputs) or len(names) != len(members)
                        or names - set(inputs) - {"target.npy"}):
                    raise ValueError("expected consecutive input_0, input_1, ... arrays and an optional target")

                def array(name: str, *, is_target: bool = False):
                    with archive.open(name) as stream:
                        header = {(1, 0): np.lib.format.read_array_header_1_0,
                                  (2, 0): np.lib.format.read_array_header_2_0}
                        version = np.lib.format.read_magic(stream)
                        if version not in header:
                            raise ValueError(f"{name[:-4]} uses unsupported NPY format {version}")
                        shape, _, dtype = header[version](stream)
                        allowed = (np.dtype("float32"), np.dtype("int64"))
                        if not is_target:
                            allowed += (np.dtype("bool"),)
                        if dtype not in allowed:
                            raise ValueError(f"{name[:-4]} requires native-endian "
                                             + ("float32 or int64" if is_target else "float32, int64, or bool"))
                        count = math.prod(shape)
                        if (any(dim <= 0 for dim in shape) or count > 2**28
                                or (not shape and not is_target)):
                            raise ValueError(f"{name[:-4]} has an unsupported tensor shape {shape}")
                        if count * dtype.itemsize != archive.getinfo(name).file_size - stream.tell():
                            raise ValueError(f"{name[:-4]} size disagrees with its NPY header")
                        stream.seek(0)
                        value = np.lib.format.read_array(stream, allow_pickle=False)
                    return np.asarray(value, order="C")

                target = array("target.npy", is_target=True) if "target.npy" in names else None
                batch = ExampleBatch(tuple(array(name) for name in ordered), target)
        except (ValueError, EOFError, zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
            raise ValueError(f"example batch {index}: {exc}") from None
        if batches and (batch.shapes != batches[0].shapes or batch.dtypes != batches[0].dtypes):
            raise ValueError(f"example batch {index}: every batch must use the same input shapes and dtypes")
        if batches and ((batch.target is None) != (batches[0].target is None)):
            raise ValueError(f"example batch {index}: supply a target in every batch or omit all targets")
        batches.append(batch)
    return batches
