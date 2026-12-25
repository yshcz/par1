use std::fs::File;
use std::io;
use std::ops::Range;

use bytes::Bytes;
use napi::bindgen_prelude::{AsyncTask, Object, Task, Uint8ArraySlice};
use napi::{Env, ScopedTask};
use napi_derive::napi;
use par1_bridge::io::{IoHints, ReadAt};
use par1_bridge::reader::{OpenOptions, ParquetFile};

use crate::error::{invalid_input, to_napi_error};
use crate::reader::options::{ParsedOpenOptions, SchemaOverride, parse_open_options};
use crate::schema::{parquet_file_metadata_to_js, parse_u64_number};

/// Native opened Parquet file holding parsed footer metadata. Calling
/// `close()` releases the underlying metadata state immediately instead of
/// waiting for GC.
#[napi]
pub struct NativeParquetFile {
    file: Option<ParquetFile>,
}

impl NativeParquetFile {
    fn new(file: ParquetFile) -> Self {
        Self { file: Some(file) }
    }

    fn require_open(&self) -> napi::Result<&ParquetFile> {
        self.file
            .as_ref()
            .ok_or_else(|| invalid_input("ParquetFile is already closed"))
    }
}

#[napi]
impl NativeParquetFile {
    #[napi]
    pub fn metadata<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        let file = self.require_open()?;
        parquet_file_metadata_to_js(env, file)
    }

    #[napi]
    pub fn row_groups_in_byte_range(&self, start: f64, end: f64) -> napi::Result<Vec<u32>> {
        let file = self.require_open()?;
        let start = parse_u64_number("start", start)?;
        let end = parse_u64_number("end", end)?;

        let rgs = file
            .footer()
            .row_groups_in_byte_range(start..end)
            .map_err(to_napi_error)?;
        Ok(rgs.into_iter().map(|i| i as u32).collect())
    }

    #[napi]
    pub fn close(&mut self) {
        self.file = None;
    }
}

enum OpenSource {
    Path(String),
    Buffer(Bytes),
}

pub struct OpenFileTask {
    source: OpenSource,
    options: OpenOptions,
    schema_override: Option<SchemaOverride>,
}

impl Task for OpenFileTask {
    type Output = NativeParquetFile;
    type JsValue = NativeParquetFile;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let pq = match &self.source {
            OpenSource::Path(path) => {
                let file = File::open(path).map_err(to_napi_error)?;
                ParquetFile::open(&file, self.options.clone()).map_err(to_napi_error)?
            }
            OpenSource::Buffer(bytes) => {
                ParquetFile::open(bytes, self.options.clone()).map_err(to_napi_error)?
            }
        };
        let pq = ParsedOpenOptions::apply_schema_override(pq, self.schema_override.as_ref())?;
        Ok(NativeParquetFile::new(pq))
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        Ok(output)
    }
}

pub struct ReadMetadataPathTask {
    path: String,
    options: OpenOptions,
    schema_override: Option<SchemaOverride>,
}

impl<'task> ScopedTask<'task> for ReadMetadataPathTask {
    type Output = ParquetFile;
    type JsValue = Object<'task>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let file = File::open(&self.path).map_err(to_napi_error)?;
        let pq = ParquetFile::open(&file, self.options.clone()).map_err(to_napi_error)?;
        ParsedOpenOptions::apply_schema_override(pq, self.schema_override.as_ref())
    }

    fn resolve(&mut self, env: &'task Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        parquet_file_metadata_to_js(env, &output)
    }
}

#[napi]
pub fn open_file_path(
    path: String,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<OpenFileTask>> {
    let parsed = parse_open_options(options, IoHints::LOCAL)?;
    Ok(AsyncTask::new(OpenFileTask {
        source: OpenSource::Path(path),
        options: parsed.open,
        schema_override: parsed.schema_override,
    }))
}

#[napi]
pub fn open_file_buffer(
    data: Uint8ArraySlice<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<OpenFileTask>> {
    let parsed = parse_open_options(options, IoHints::IN_MEMORY)?;
    let bytes = Bytes::copy_from_slice(data.as_ref());
    Ok(AsyncTask::new(OpenFileTask {
        source: OpenSource::Buffer(bytes),
        options: parsed.open,
        schema_override: parsed.schema_override,
    }))
}

#[napi]
pub fn open_file_buffer_sync(
    data: Uint8ArraySlice<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<NativeParquetFile> {
    let parsed = parse_open_options(options, IoHints::IN_MEMORY)?;
    let bytes = Bytes::copy_from_slice(data.as_ref());
    let pq = ParquetFile::open(&bytes, parsed.open).map_err(to_napi_error)?;
    let pq = ParsedOpenOptions::apply_schema_override(pq, parsed.schema_override.as_ref())?;
    Ok(NativeParquetFile::new(pq))
}

#[napi]
pub fn read_metadata_path(
    path: String,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<ReadMetadataPathTask>> {
    let parsed = parse_open_options(options, IoHints::LOCAL)?;
    Ok(AsyncTask::new(ReadMetadataPathTask {
        path,
        options: parsed.open,
        schema_override: parsed.schema_override,
    }))
}

struct BorrowedSlice<'a>(&'a [u8]);

impl ReadAt for BorrowedSlice<'_> {
    fn size(&self) -> io::Result<u64> {
        Ok(self.0.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        if range.start > range.end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid read range: start > end",
            ));
        }
        let len = self.0.len() as u64;
        if range.end > len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read range exceeds buffer length",
            ));
        }

        let start = range.start as usize;
        let end = range.end as usize;
        Ok(Bytes::copy_from_slice(&self.0[start..end]))
    }

    fn hints(&self) -> IoHints {
        IoHints::IN_MEMORY
    }
}

/// Zero-copy synchronous metadata read borrowing the JS `Uint8Array` directly
/// for the duration of the call (copying only the footer byte range).
#[napi]
pub fn read_metadata_buffer_sync<'env>(
    env: &'env Env,
    data: Uint8ArraySlice<'env>,
    options: Option<Object<'env>>,
) -> napi::Result<Object<'env>> {
    let parsed = parse_open_options(options, IoHints::IN_MEMORY)?;
    let slice = BorrowedSlice(data.as_ref());
    let pq = ParquetFile::open(&slice, parsed.open).map_err(to_napi_error)?;
    let pq = ParsedOpenOptions::apply_schema_override(pq, parsed.schema_override.as_ref())?;
    parquet_file_metadata_to_js(env, &pq)
}
