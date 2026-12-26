"""Reading from and writing to Python file objects of all kinds."""

from __future__ import annotations

import io
import os
import threading
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pytest
from arro3.io import (
    infer_csv_schema,
    infer_json_schema,
    read_csv,
    read_ipc,
    read_ipc_stream,
    read_json,
    read_parquet,
    write_csv,
    write_ipc,
    write_ipc_stream,
    write_json,
    write_ndjson,
    write_parquet,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# More than fits into one chunk, so that rows span chunk boundaries.
TABLE = pa.table(
    {
        "a": pa.array(range(100_000)),
        "b": pa.array([None if i % 7 == 0 else f"row {i}" for i in range(100_000)]),
    },
)

FORMATS: dict[str, tuple[Callable, Callable]] = {
    "csv": (write_csv, lambda f: read_csv(f, TABLE.schema, has_header=True)),
    "ndjson": (write_ndjson, lambda f: read_json(f, TABLE.schema)),
    "ipc": (write_ipc, read_ipc),
    "ipc_stream": (write_ipc_stream, read_ipc_stream),
    "parquet": (write_parquet, read_parquet),
}
SEQUENTIAL = ["csv", "ndjson", "ipc_stream"]


def written(fmt: str) -> bytes:
    file = io.BytesIO()
    FORMATS[fmt][0](TABLE, file)
    return file.getvalue()


class ShortReads(io.RawIOBase):
    """Returns less than asked for, as unbuffered files may."""

    def __init__(self, data: bytes) -> None:
        self.inner = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.inner.seek(offset, whence)

    def tell(self) -> int:
        return self.inner.tell()

    def readinto(self, buffer: Any) -> int:
        return self.inner.readinto(memoryview(buffer)[:12_345])


@pytest.mark.parametrize("fmt", FORMATS)
def test_round_trip(fmt: str, tmp_path: Path):
    write, read = FORMATS[fmt]
    path = tmp_path / "file"
    with path.open("wb") as file:
        write(TABLE, file)

    data = path.read_bytes()
    assert data == written(fmt)
    assert pa.table(read(path)) == TABLE
    assert pa.table(read(data)) == TABLE
    assert pa.table(read(io.BytesIO(data))) == TABLE
    assert pa.table(read(ShortReads(data))) == TABLE
    with path.open("rb") as file:
        assert pa.table(read(file)) == TABLE


@pytest.mark.parametrize("fmt", SEQUENTIAL)
def test_read_pipe(fmt: str):
    data = written(fmt)
    read_fd, write_fd = os.pipe()

    def feed() -> None:
        with os.fdopen(write_fd, "wb") as file:
            file.write(data)

    thread = threading.Thread(target=feed)
    thread.start()
    with os.fdopen(read_fd, "rb") as file:
        assert pa.table(FORMATS[fmt][1](file)) == TABLE
    thread.join()


@pytest.mark.parametrize("fmt", FORMATS)
def test_write_pipe(fmt: str):
    read_fd, write_fd = os.pipe()
    received = []

    def drain() -> None:
        with os.fdopen(read_fd, "rb") as file:
            received.append(file.read())

    thread = threading.Thread(target=drain)
    thread.start()
    with os.fdopen(write_fd, "wb") as file:
        FORMATS[fmt][0](TABLE, file)
    thread.join()
    assert received == [written(fmt)]


@pytest.mark.parametrize("fmt", ["ipc", "parquet"])
def test_random_access_needs_seek(fmt: str):
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    with os.fdopen(read_fd, "rb") as file, pytest.raises(TypeError, match="seek"):
        FORMATS[fmt][1](file)


@pytest.mark.parametrize("fmt", FORMATS)
def test_text_file(fmt: str):
    write, read = FORMATS[fmt]
    with pytest.raises(TypeError, match="binary file-like object"):
        read(io.StringIO())
    with pytest.raises(TypeError, match="binary file-like object"):
        write(TABLE, io.StringIO())


def test_infer_schema():
    assert infer_csv_schema(io.BytesIO(written("csv")), has_header=True).names == [
        "a",
        "b",
    ]
    file = io.BytesIO()
    write_ndjson(TABLE, file)
    assert infer_json_schema(io.BytesIO(file.getvalue())).names == ["a", "b"]


def test_write_json():
    file = io.BytesIO()
    write_json(TABLE, file)
    assert file.getvalue().endswith(b"}]")
