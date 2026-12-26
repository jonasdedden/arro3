use std::collections::HashMap;
use std::io::{ErrorKind, Read};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchReader};
use arrow_buffer::Buffer;
use arrow_ipc::convert::try_fb_to_schema;
use arrow_ipc::reader::{read_dictionary, read_footer_length, read_record_batch, FileDecoder};
use arrow_ipc::writer::IpcWriteOptions;
use arrow_ipc::{root_as_footer, root_as_message, Block};
use arrow_schema::{ArrowError, SchemaRef};
use bytes::Bytes;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::error::PyArrowResult;
use pyo3_arrow::export::Arro3RecordBatchReader;
use pyo3_arrow::input::AnyRecordBatch;
use pyo3_arrow::PyRecordBatchReader;

use crate::utils::{FileWriter, RandomAccessReader, SequentialReader};

/// Read an Arrow IPC file to an Arrow RecordBatchReader
#[pyfunction]
pub fn read_ipc(file: RandomAccessReader) -> PyArrowResult<Arro3RecordBatchReader> {
    let reader = IpcFileReader::try_new(file)?;
    Ok(PyRecordBatchReader::new(Box::new(reader)).into())
}

/// Read an Arrow IPC Stream file to an Arrow RecordBatchReader
#[pyfunction]
pub fn read_ipc_stream(file: SequentialReader) -> PyArrowResult<Arro3RecordBatchReader> {
    let reader = IpcStreamReader::try_new(file)?;
    Ok(PyRecordBatchReader::new(Box::new(reader)).into())
}

/// Like [`arrow_ipc::reader::FileReader`], but the batches keep the bytes that were read instead of
/// a copy.
struct IpcFileReader {
    file: RandomAccessReader,
    decoder: FileDecoder,
    schema: SchemaRef,
    blocks: std::vec::IntoIter<Block>,
}

impl IpcFileReader {
    fn try_new(file: RandomAccessReader) -> Result<Self, ArrowError> {
        const TRAILER_LEN: usize = 10;
        let too_short = || ArrowError::ParseError("Arrow file is too short".to_string());

        let trailer_start = file.try_len()?.checked_sub(TRAILER_LEN as u64);
        let trailer_start = trailer_start.ok_or_else(too_short)?;
        let trailer = file.read_bytes_at(trailer_start, TRAILER_LEN)?;
        let footer_len = read_footer_length(trailer[..].try_into().map_err(|_| too_short())?)?;
        let footer_start = trailer_start.checked_sub(footer_len as u64);
        let footer = file.read_bytes_at(footer_start.ok_or_else(too_short)?, footer_len)?;
        let footer = root_as_footer(&footer).map_err(|err| {
            ArrowError::ParseError(format!("Unable to get root as footer: {err:?}"))
        })?;

        let schema = footer.schema().ok_or_else(|| {
            ArrowError::ParseError("Unable to get schema from IPC Footer".to_string())
        })?;
        if !schema.endianness().equals_to_target_endianness() {
            return Err(ArrowError::IpcError(
                "the endianness of the source system does not match the endianness of the target system.".to_string(),
            ));
        }
        let schema = Arc::new(try_fb_to_schema(schema)?);
        let blocks = footer.recordBatches().ok_or_else(|| {
            ArrowError::ParseError("Unable to get record batches from IPC Footer".to_string())
        })?;

        let mut decoder = FileDecoder::new(schema.clone(), footer.version());
        for block in footer.dictionaries().iter().flatten() {
            decoder.read_dictionary(block, &read_block(&file, block)?)?;
        }

        Ok(Self {
            decoder,
            schema,
            blocks: blocks.iter().copied().collect::<Vec<_>>().into_iter(),
            file,
        })
    }
}

fn read_block(file: &RandomAccessReader, block: &Block) -> Result<Buffer, ArrowError> {
    let parse = || {
        let len = i64::from(block.metaDataLength()).checked_add(block.bodyLength())?;
        Some((block.offset().try_into().ok()?, len.try_into().ok()?))
    };
    let (offset, len) =
        parse().ok_or_else(|| ArrowError::ParseError(format!("Invalid IPC block: {block:?}")))?;
    Ok(file.read_bytes_at(offset, len)?.into())
}

impl Iterator for IpcFileReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let block = self.blocks.next()?;
        read_block(&self.file, &block)
            .and_then(|data| self.decoder.read_record_batch(&block, &data))
            .transpose()
    }
}

impl RecordBatchReader for IpcFileReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Like [`arrow_ipc::reader::StreamReader`], but the batches keep the bytes that were read instead
/// of a copy.
struct IpcStreamReader {
    file: SequentialReader,
    schema: SchemaRef,
    dictionaries: HashMap<i64, ArrayRef>,
    finished: bool,
}

impl IpcStreamReader {
    fn try_new(mut file: SequentialReader) -> Result<Self, ArrowError> {
        let (metadata, _) = file.attached_once(read_message)?.ok_or_else(|| {
            ArrowError::IpcError("Expected schema message, found empty stream.".to_string())
        })?;
        let message = parse_message(&metadata)?;
        let schema = message.header_as_schema().ok_or_else(|| {
            ArrowError::IpcError(format!(
                "Expected a schema as the first message in the stream, got: {:?}",
                message.header_type()
            ))
        })?;
        Ok(Self {
            schema: Arc::new(try_fb_to_schema(schema)?),
            file,
            dictionaries: HashMap::new(),
            finished: false,
        })
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>, ArrowError> {
        while let Some((metadata, body)) = self.file.attached_once(read_message)? {
            let message = parse_message(&metadata)?;
            let version = message.version();
            if let Some(batch) = message.header_as_record_batch() {
                let schema = self.schema.clone();
                return read_record_batch(&body, batch, schema, &self.dictionaries, None, &version)
                    .map(Some);
            } else if let Some(batch) = message.header_as_dictionary_batch() {
                read_dictionary(&body, batch, &self.schema, &mut self.dictionaries, &version)?;
            } else {
                return Err(ArrowError::IpcError(format!(
                    "Expected a record batch, but found: {:?}",
                    message.header_type()
                )));
            }
        }
        Ok(None)
    }
}

fn parse_message(metadata: &[u8]) -> Result<arrow_ipc::Message<'_>, ArrowError> {
    root_as_message(metadata)
        .map_err(|err| ArrowError::ParseError(format!("Unable to get root as message: {err:?}")))
}

/// Read the metadata and the body of the next message, or `None` at the end of the stream.
fn read_message(file: &mut SequentialReader) -> Result<Option<(Bytes, Buffer)>, ArrowError> {
    const CONTINUATION_MARKER: [u8; 4] = [0xff; 4];

    let mut len = [0; 4];
    match file.read_exact(&mut len) {
        // A stream may end without the end-of-stream marker.
        Err(err) if err.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        result => result?,
    }
    // Before version 0.15 of the format, there was no marker.
    if len == CONTINUATION_MARKER {
        file.read_exact(&mut len)?;
    }
    let len = i32::from_le_bytes(len);
    if len == 0 {
        return Ok(None);
    }
    let len = usize::try_from(len)
        .map_err(|_| ArrowError::ParseError(format!("Invalid metadata length: {len}")))?;
    let metadata = file.read_bytes(len)?;

    let len = parse_message(&metadata)?.bodyLength();
    let len = usize::try_from(len)
        .map_err(|_| ArrowError::ParseError(format!("Invalid IPC message body length: {len}")))?;
    let body = file.read_bytes(len)?;
    Ok(Some((metadata, body.into())))
}

impl Iterator for IpcStreamReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let batch = self.next_batch().transpose();
        self.finished = batch.is_none();
        batch
    }
}

impl RecordBatchReader for IpcStreamReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[allow(clippy::upper_case_acronyms)]
pub enum IpcCompression {
    LZ4,
    ZSTD,
}

impl<'py> FromPyObject<'_, 'py> for IpcCompression {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        let s: String = obj.extract()?;
        match s.to_lowercase().as_str() {
            "lz4" | "lz4_frame" | "lz4frame" => Ok(Self::LZ4),
            "zstd" => Ok(Self::ZSTD),
            _ => Err(PyValueError::new_err(
                "Unexpected compression. Should be one of 'LZ4', 'ZSTD'.",
            )),
        }
    }
}

impl From<IpcCompression> for arrow_ipc::CompressionType {
    fn from(value: IpcCompression) -> Self {
        match value {
            IpcCompression::LZ4 => Self::LZ4_FRAME,
            IpcCompression::ZSTD => Self::ZSTD,
        }
    }
}

/// Write an Arrow Table or stream to an IPC File
#[pyfunction]
#[pyo3(
    signature = (data, file, *, compression = IpcCompression::LZ4),
    text_signature = "(data, file, *, compression = 'LZ4')")
]
pub fn write_ipc(
    data: AnyRecordBatch,
    file: FileWriter,
    compression: Option<IpcCompression>,
) -> PyArrowResult<()> {
    let buf_writer = file.buffered();
    let reader = data.into_reader()?;
    let options = IpcWriteOptions::default().try_with_compression(compression.map(|x| x.into()))?;
    let mut writer =
        arrow_ipc::writer::FileWriter::try_new_with_options(buf_writer, &reader.schema(), options)?;
    for batch in reader {
        writer.write(&batch?)?;
    }
    writer.finish()?;
    Ok(())
}

/// Write an Arrow Table or stream to an IPC Stream
#[pyfunction]
#[pyo3(
    signature = (data, file, *, compression = IpcCompression::LZ4),
    text_signature = "(data, file, *, compression = 'LZ4')")
]
pub fn write_ipc_stream(
    data: AnyRecordBatch,
    file: FileWriter,
    compression: Option<IpcCompression>,
) -> PyArrowResult<()> {
    let buf_writer = file.buffered();
    let reader = data.into_reader()?;
    let options = IpcWriteOptions::default().try_with_compression(compression.map(|x| x.into()))?;
    let mut writer = arrow_ipc::writer::StreamWriter::try_new_with_options(
        buf_writer,
        &reader.schema(),
        options,
    )?;
    for batch in reader {
        writer.write(&batch?)?;
    }
    writer.finish()?;
    Ok(())
}
