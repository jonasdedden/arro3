use bytes::{Buf, Bytes};
use parquet::errors::ParquetError;
use parquet::file::reader::{ChunkReader, Length};
use pyo3_io::{PyBinaryIO, PyBinaryWrite};

use pyo3::buffer::PyUntypedBuffer;
use pyo3::prelude::*;
use pyo3_bytes::PyBytes;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

/// Represents a path `File`, a file-like object `FileLike`, or an in-memory `Buffer`
///
/// `SEEK` is whether the file-like object must support random access.
#[derive(Debug)]
pub enum FileReader<const SEEK: bool> {
    File(File),
    FileLike(PyBinaryIO<true, false, SEEK, false>),
    /// What is left of any Python object supporting the buffer protocol, referenced without copying.
    Buffer {
        data: Bytes,
        /// Whether Python code can change `data`.
        writable: bool,
    },
}

/// Input for formats that are read from front to back, so pipes and sockets work too.
pub type SequentialReader = FileReader<false>;

/// Input for formats that need random access.
pub type RandomAccessReader = FileReader<true>;

impl<'py, const SEEK: bool> FromPyObject<'_, 'py> for FileReader<SEEK> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(path) = obj.extract::<PathBuf>() {
            Ok(Self::File(File::open(path)?))
        } else if let Ok(path) = obj.extract::<String>() {
            Ok(Self::File(File::open(path)?))
        } else if let Ok(buffer) = obj.extract::<PyBytes>() {
            Ok(Self::Buffer {
                data: buffer.into_inner(),
                writable: !PyUntypedBuffer::get(&obj)?.readonly(),
            })
        } else {
            Ok(Self::FileLike(obj.extract()?))
        }
    }
}

impl<const SEEK: bool> FileReader<SEEK> {
    /// Call `f`, which uses this reader several times. For a file-like object, stay attached to the
    /// interpreter meanwhile, as every time we attach we may have to wait for the GIL.
    pub fn attached_once<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        match self {
            Self::FileLike(_) => Python::attach(|_| f(self)),
            Self::File(_) | Self::Buffer { .. } => f(self),
        }
    }

    /// Read exactly `len` bytes.
    ///
    /// For a file-like object this keeps the `bytes` that Python returns instead of copying them.
    ///
    /// The result never changes, so arrays may refer to it: arrow validates offsets and UTF-8 only
    /// once, so if Python code changed them later, that could crash.
    pub fn read_bytes(&mut self, len: usize) -> std::io::Result<Bytes> {
        match self {
            Self::File(f) => {
                // Don't trust `len` with an allocation: it can come from a corrupt file.
                let mut buffer = Vec::with_capacity(len.min(MAX_PREALLOCATION));
                if f.take(len as u64).read_to_end(&mut buffer)? < len {
                    return Err(ErrorKind::UnexpectedEof.into());
                }
                Ok(buffer.into())
            }
            Self::FileLike(f) => Python::attach(|py| {
                let bytes = f.bind(py).read_bytes_exact(len)?;
                Ok(bytes.extract::<PyBytes>()?.into_inner())
            }),
            Self::Buffer { data, .. } if len > data.len() => Err(ErrorKind::UnexpectedEof.into()),
            Self::Buffer { data, writable } => {
                let bytes = data.split_to(len);
                Ok(if *writable {
                    Bytes::copy_from_slice(&bytes)
                } else {
                    bytes
                })
            }
        }
    }

    /// Read a chunk of about `size` bytes, or nothing at the end of the input.
    fn read_chunk(&mut self, size: usize) -> std::io::Result<Bytes> {
        match self {
            Self::File(f) => {
                let mut buffer = Vec::with_capacity(size);
                f.take(size as u64).read_to_end(&mut buffer)?;
                Ok(buffer.into())
            }
            Self::FileLike(f) => Python::attach(|py| {
                let bytes = f.bind(py).read_bytes(size)?;
                Ok(bytes.extract::<PyBytes>()?.into_inner())
            }),
            Self::Buffer { data, .. } => Ok(std::mem::take(data)),
        }
    }
}

/// How much [`ChunkedReader`] reads and [`FileWriter::buffered`] writes at once.
///
/// Reading or writing a Python file usually releases the GIL. While another thread runs Python
/// code, getting it back takes milliseconds, however little was read or written.
const CHUNK_SIZE: usize = 1024 * 1024;

/// The most memory to allocate before any of the data has been read.
const MAX_PREALLOCATION: usize = 64 * 1024 * 1024;

impl RandomAccessReader {
    fn try_clone(&self) -> std::io::Result<Self> {
        match self {
            Self::File(f) => Ok(Self::File(f.try_clone()?)),
            Self::FileLike(f) => Ok(Self::FileLike(f.clone())),
            // `Bytes` is reference counted, so this does not copy the data.
            Self::Buffer { data, writable } => Ok(Self::Buffer {
                data: data.clone(),
                writable: *writable,
            }),
        }
    }

    /// Continue at `start`. Call this at most once, as a buffer counts from what is left of it.
    fn skip_to(&mut self, start: u64) -> std::io::Result<()> {
        match self {
            Self::File(f) => f.seek(SeekFrom::Start(start)).map(drop),
            Self::FileLike(f) => f.seek(SeekFrom::Start(start)).map(drop),
            Self::Buffer { data, .. } => match usize::try_from(start) {
                Ok(start) if start <= data.len() => {
                    data.advance(start);
                    Ok(())
                }
                _ => Err(ErrorKind::UnexpectedEof.into()),
            },
        }
    }

    /// Read exactly `len` bytes from `start` on.
    pub fn read_bytes_at(&self, start: u64, len: usize) -> std::io::Result<Bytes> {
        self.try_clone()?.attached_once(|reader| {
            reader.skip_to(start)?;
            reader.read_bytes(len)
        })
    }

    /// Like [`Length::len`], which can't return an error.
    pub fn try_len(&self) -> std::io::Result<u64> {
        match self {
            Self::File(f) => Ok(f.metadata()?.len()),
            Self::Buffer { data, .. } => Ok(data.len() as u64),
            Self::FileLike(f) => Python::attach(|py| {
                let mut file = f.bind(py);
                let pos = file.stream_position()?;
                let len = file.seek(SeekFrom::End(0))?;
                file.seek(SeekFrom::Start(pos))?;
                Ok(len)
            }),
        }
    }
}

impl<const SEEK: bool> Read for FileReader<SEEK> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(f) => f.read(buf),
            Self::FileLike(f) => f.read(buf),
            Self::Buffer { data, .. } => {
                let len = buf.len().min(data.len());
                buf[..len].copy_from_slice(&data.split_to(len));
                Ok(len)
            }
        }
    }
}

impl Length for RandomAccessReader {
    fn len(&self) -> u64 {
        // Callers use `try_len` first, so this fails only if the file changes its mind.
        self.try_len().unwrap()
    }
}

impl ChunkReader for RandomAccessReader {
    type T = BufReader<LazySeek>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(BufReader::new(LazySeek {
            reader: self.try_clone()?,
            start: Some(start),
        }))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        self.read_bytes_at(start, length)
            .map_err(|err| match err.kind() {
                ErrorKind::UnexpectedEof => ParquetError::EOF(format!(
                    "Expected to read {length} bytes at offset {start}, but the input ended early"
                )),
                _ => err.into(),
            })
    }
}

/// Seeks as part of the first read, to attach to the interpreter only once for both, or not at all
/// if nothing is read.
pub struct LazySeek {
    reader: RandomAccessReader,
    start: Option<u64>,
}

impl Read for LazySeek {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let start = &mut self.start;
        self.reader.attached_once(|reader| {
            if let Some(offset) = *start {
                reader.skip_to(offset)?;
                *start = None;
            }
            reader.read(buf)
        })
    }
}

/// Reads a [`SequentialReader`] in large chunks, without copying them.
pub struct ChunkedReader {
    reader: SequentialReader,
    /// What is left of the last chunk.
    chunk: Bytes,
    /// How much to read next.
    size: usize,
}

impl ChunkedReader {
    pub fn new(reader: SequentialReader) -> Self {
        Self {
            reader,
            chunk: Bytes::new(),
            size: CHUNK_SIZE,
        }
    }
}

impl BufRead for ChunkedReader {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.chunk.is_empty() {
            self.chunk = self.reader.read_chunk(self.size)?;
            // Some files, like sockets, return little at a time. Don't allocate much more.
            self.size = (2 * self.chunk.len()).clamp(8 * 1024, CHUNK_SIZE);
        }
        Ok(&self.chunk)
    }

    fn consume(&mut self, amount: usize) {
        self.chunk.advance(amount);
    }
}

impl Read for ChunkedReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let read = self.fill_buf()?.read(buf)?;
        self.consume(read);
        Ok(read)
    }
}

/// Represents either a path `File` or a file-like object `FileLike`
#[derive(Debug)]
pub enum FileWriter {
    File(File),
    FileLike(PyBinaryWrite),
}

impl<'py> FromPyObject<'_, 'py> for FileWriter {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(path) = obj.extract::<PathBuf>() {
            Ok(Self::File(File::create(path)?))
        } else if let Ok(path) = obj.extract::<String>() {
            Ok(Self::File(File::create(path)?))
        } else {
            Ok(Self::FileLike(obj.extract()?))
        }
    }
}

impl FileWriter {
    /// Collects small writes into large chunks. Flush this when done, to not miss any errors.
    pub fn buffered(self) -> BufWriter<Self> {
        BufWriter::with_capacity(CHUNK_SIZE, self)
    }
}

impl Write for FileWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::File(f) => f.write(buf),
            Self::FileLike(f) => f.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::File(f) => f.flush(),
            Self::FileLike(f) => f.flush(),
        }
    }
}

/// Ignores requests to flush, for writers that make one after every batch.
pub struct WithoutFlush<W>(pub W);

impl<W: Write> Write for WithoutFlush<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
