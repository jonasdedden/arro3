"""Reading from and writing to Python file objects of all kinds."""

from __future__ import annotations

import gzip
import io
import os
import threading
from functools import partial
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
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
NO_COMPRESSION = {"ipc": {"compression": None}, "ipc_stream": {"compression": None}}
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


@pytest.mark.parametrize("fmt", FORMATS)
def test_write_error(fmt: str):
    """An error is raised even if it only occurs when the last chunk is written."""

    class Full(io.BytesIO):
        def write(self, _: Any) -> int:
            raise OSError("disk full")

    with pytest.raises(Exception, match="disk full"):
        FORMATS[fmt][0](TABLE.slice(0, 1), Full())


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


@pytest.mark.parametrize("compression", [None, "lz4", "zstd"])
def test_read_ipc_dictionaries(compression: str | None):
    table = TABLE.set_column(1, "b", TABLE["b"].dictionary_encode())
    options = pa.ipc.IpcWriteOptions(compression=compression)
    for new, read in [
        (pa.ipc.new_file, read_ipc),
        (pa.ipc.new_stream, read_ipc_stream),
    ]:
        file = io.BytesIO()
        with new(file, table.schema, options=options) as writer:
            writer.write_table(table, max_chunksize=30_000)
        file.seek(0)
        assert pa.table(read(file)) == table


def test_read_ipc_stream_replaced_dictionary():
    schema = pa.schema({"a": pa.dictionary(pa.int32(), pa.string())})
    batches = [
        pa.record_batch([pa.array(values).dictionary_encode()], schema=schema)
        for values in (["a", "b"], ["c"], ["d", "a", "d"])
    ]
    file = io.BytesIO()
    with pa.ipc.new_stream(file, schema) as writer:
        for batch in batches:
            writer.write_batch(batch)
    file.seek(0)
    assert [pa.record_batch(batch) for batch in read_ipc_stream(file)] == batches


def test_read_ipc_stream_stops_at_its_end():
    """Whatever follows the stream is left in the file."""
    file = io.BytesIO(written("ipc_stream") * 2 + b"rest")
    assert pa.table(read_ipc_stream(file)) == TABLE
    assert pa.table(read_ipc_stream(file)) == TABLE
    assert file.read() == b"rest"


@pytest.mark.parametrize("fmt", ["ipc", "ipc_stream", "parquet"])
@pytest.mark.parametrize("string_type", [pa.string(), pa.string_view()])
def test_reused_buffer(fmt: str, string_type: pa.DataType):
    """Overwriting a buffer does not change, or even break, what was read from it."""
    if fmt == "parquet" and string_type == pa.string_view():
        write = partial(pq.write_table, compression="none", use_dictionary=False)
    else:
        write = partial(FORMATS[fmt][0], **NO_COMPRESSION.get(fmt, {}))
    tables = [
        pa.table({"a": pa.array([f"{char} is longer than 12 bytes"] * 9, string_type)})
        for char in "xy"
    ]
    messages = []
    for table in tables:
        file = io.BytesIO()
        write(table, file)
        messages.append(file.getvalue())

    buffer = bytearray(max(map(len, messages)))
    read = []
    for message in messages:
        view = memoryview(buffer)[: len(message)]
        view[:] = message
        read.append(pa.table(FORMATS[fmt][1](view)))
    buffer[:] = b"\xff" * len(buffer)
    for table, expected in zip(read, tables):
        table.validate(full=True)
        assert table == expected


@pytest.mark.parametrize("fmt", ["ipc", "ipc_stream"])
def test_read_ipc_does_not_copy_bytes(fmt: str):
    file = io.BytesIO()
    FORMATS[fmt][0](TABLE, file, compression=None)
    data = file.getvalue()
    table = pa.table(FORMATS[fmt][1](data))
    start = pa.py_buffer(data).address
    values = table["a"].chunk(0).buffers()[1]
    assert start <= values.address < start + len(data)


@pytest.mark.parametrize("fmt", ["ipc", "parquet"])
def test_seek_error(fmt: str):
    """A failing seek raises an `Exception` rather than a `PanicException`."""

    class Unseekable(io.BytesIO):
        def seek(self, *_: Any) -> int:
            raise OSError("cannot seek")

    with pytest.raises(Exception, match="cannot seek"):
        FORMATS[fmt][1](Unseekable(written(fmt)))


@pytest.mark.parametrize("fmt", FORMATS)
def test_small_batches_are_collected(fmt: str):
    """Small batches don't each cause a write or a flush of the file."""

    class Counting(io.BytesIO):
        writes = flushes = 0

        def write(self, data: Any) -> int:
            self.writes += 1
            return super().write(data)

        def flush(self) -> None:
            self.flushes += 1
            super().flush()

    file = Counting()
    batches = TABLE.slice(0, 10_000).to_batches(max_chunksize=100)
    FORMATS[fmt][0](pa.Table.from_batches(batches), file)
    assert file.writes <= 2
    assert file.flushes == 1
    assert pa.table(FORMATS[fmt][1](file.getvalue())) == TABLE.slice(0, 10_000)


def test_write_csv_gzip():
    file = io.BytesIO()
    with gzip.GzipFile(fileobj=file, mode="wb") as compressed:
        write_csv(TABLE, compressed)
    assert gzip.decompress(file.getvalue()) == written("csv")


@pytest.mark.parametrize("fmt", ["ipc", "ipc_stream"])
def test_read_ipc_truncated(fmt: str):
    data = written(fmt)
    for end in [0, 5, 100, len(data) // 2, len(data) - 20]:
        with pytest.raises(Exception):  # noqa: B017, PT011
            pa.table(FORMATS[fmt][1](io.BytesIO(data[:end])))
