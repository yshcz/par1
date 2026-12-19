//! The footer: its location in the file and its `FileMetaData`.

use std::ops::Range;
use std::sync::Arc;

use super::row_group::read_row_groups;
use super::schema::read_schema;
use super::skip::ColumnChunkSkipper;
use super::{
    DecodeResult, Fields, MetadataOptions, footer_error, lossy_string, read_list, require,
};
use crate::errors::{ParquetError, Result};
use crate::metadata::fields::*;
use crate::metadata::{DecodedFooter, FileProperties, KeyValue, PARQUET_MAGIC};
use crate::schema::SchemaDescriptor;
use crate::thrift::{Decoder, ElementType, FieldType, ThriftError};
use crate::types::{ColumnOrder, SortOrder};

/// The bytes after the footer: its length as a little-endian `u32` and
/// [`PARQUET_MAGIC`].
pub const FOOTER_TAIL_LEN: usize = 8;

/// The magic of a file with an encrypted footer.
const ENCRYPTED_FOOTER_MAGIC: &[u8; 4] = b"PARE";

/// `KeyValue`: `key` and a stop.
const MIN_KEY_VALUE_LEN: usize = 3;

/// Where the footer of a file is, from [`locate_footer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FooterLocation {
    file_len: u64,
    metadata_len: usize,
}

impl FooterLocation {
    /// The length of the Thrift `FileMetaData`.
    #[inline]
    pub fn metadata_len(&self) -> usize {
        self.metadata_len
    }

    /// The file offset of the Thrift `FileMetaData`.
    #[inline]
    pub fn metadata_offset(&self) -> u64 {
        self.file_len - FOOTER_TAIL_LEN as u64 - self.metadata_len as u64
    }

    /// The file range of the Thrift `FileMetaData`.
    #[inline]
    pub fn metadata_range(&self) -> Range<u64> {
        let start = self.metadata_offset();
        start..start + self.metadata_len as u64
    }

    /// The number of bytes at the end of the file that hold the footer and
    /// its tail. [`locate_footer`] rejects a footer for which this would
    /// overflow `usize` (only possible where `usize` has 32 bits).
    #[inline]
    pub fn footer_len(&self) -> usize {
        self.metadata_len + FOOTER_TAIL_LEN
    }

    /// The Thrift `FileMetaData` within `tail`, the last bytes of the file,
    /// if they hold all of it; otherwise read [`Self::metadata_range`].
    pub fn metadata_in<'a>(&self, tail: &'a [u8]) -> Option<&'a [u8]> {
        let start = tail.len().checked_sub(self.footer_len())?;
        tail.get(start..start + self.metadata_len)
    }
}

/// Reads the footer length from the last [`FOOTER_TAIL_LEN`] bytes of `tail`
/// and checks the magic.
pub(super) fn tail_metadata_len(tail: &[u8]) -> Result<usize> {
    let Some(&[l0, l1, l2, l3, m0, m1, m2, m3]) = tail.last_chunk::<FOOTER_TAIL_LEN>() else {
        return Err(ParquetError::eof_fmt(format_args!(
            "A Parquet file ends with {FOOTER_TAIL_LEN} bytes of footer length and magic, got {} bytes",
            tail.len()
        )));
    };
    let magic = [m0, m1, m2, m3];
    if &magic == ENCRYPTED_FOOTER_MAGIC {
        return Err(ParquetError::nyi(
            "Parquet files with an encrypted footer are not supported",
        ));
    }
    if &magic != PARQUET_MAGIC {
        return Err(ParquetError::general(
            "Invalid Parquet file. Corrupt footer",
        ));
    }
    let len = u32::from_le_bytes([l0, l1, l2, l3]);
    // So that `FooterLocation::footer_len` cannot overflow; a footer that
    // big could not be held in memory on such a target anyway.
    usize::try_from(len)
        .ok()
        .filter(|len| len.checked_add(FOOTER_TAIL_LEN).is_some())
        .ok_or_else(|| {
            ParquetError::general_fmt(format_args!(
                "Footer of {len} bytes and its tail do not fit usize"
            ))
        })
}

/// Finds the footer of a file of `file_len` bytes from `tail`, its last
/// bytes (at least [`FOOTER_TAIL_LEN`]): checks the magic (an encrypted
/// footer is [`ParquetErrorKind::NYI`](crate::errors::ParquetErrorKind::NYI)) and that the footer, its tail and the
/// leading magic fit in the file.
///
/// ```
/// use par1_format::metadata::locate_footer;
///
/// let file = [b"PAR1".as_slice(), &[0xaa; 20], &20u32.to_le_bytes(), b"PAR1"].concat();
/// let tail = &file[file.len() - 28..];
/// let footer = locate_footer(tail, file.len() as u64).unwrap();
/// assert_eq!(footer.metadata_range(), 4..24);
/// assert_eq!(footer.metadata_in(tail), Some(&[0xaa; 20][..]));
/// assert!(footer.metadata_in(&tail[1..]).is_none());
/// ```
pub fn locate_footer(tail: &[u8], file_len: u64) -> Result<FooterLocation> {
    if !u64::try_from(tail.len()).is_ok_and(|len| len <= file_len) {
        return Err(ParquetError::general_fmt(format_args!(
            "A tail of {} bytes is longer than the file of {file_len} bytes",
            tail.len()
        )));
    }
    let metadata_len = tail_metadata_len(tail)?;
    let needed = (metadata_len as u64)
        .saturating_add(FOOTER_TAIL_LEN as u64)
        .saturating_add(PARQUET_MAGIC.len() as u64);
    if needed > file_len {
        return Err(ParquetError::general_fmt(format_args!(
            "Invalid Parquet file. Reported metadata length of {metadata_len} + {FOOTER_TAIL_LEN} byte footer, but file is only {file_len} bytes"
        )));
    }
    Ok(FooterLocation {
        file_len,
        metadata_len,
    })
}

/// Decodes a footer as [`crate::metadata::encode_footer`] appends it: `buf` ends with
/// the Thrift `FileMetaData`, its length and [`PARQUET_MAGIC`]; bytes before
/// the metadata are ignored. See [`decode_footer_body`].
pub fn decode_footer(buf: &[u8], options: &MetadataOptions) -> Result<DecodedFooter> {
    let len = tail_metadata_len(buf)?;
    let end = buf.len() - FOOTER_TAIL_LEN;
    let Some(start) = end.checked_sub(len) else {
        return Err(ParquetError::eof_fmt(format_args!(
            "Footer of {len} bytes, but only {end} bytes precede its length"
        )));
    };
    decode_footer_body(&buf[start..end], options)
}

/// Decodes the Thrift `FileMetaData` body, the inverse of
/// [`crate::metadata::encode_footer_body`]. Out-of-line page indexes are
/// decoded separately with [`decode_page_indexes`](super::decode_page_indexes).
/// Bytes after the struct are ignored.
///
/// The schema is rebuilt with [`schema_from_elements`](crate::schema::schema_from_elements); every row group
/// must have one chunk per leaf, and the column orders, if any, one per
/// leaf. Row group ordinals are kept as written: none are filled in.
pub fn decode_footer_body(buf: &[u8], options: &MetadataOptions) -> Result<DecodedFooter> {
    let mut r = Decoder::new(buf);
    let mut version = None;
    let mut schema: Option<Arc<SchemaDescriptor>> = None;
    let mut num_rows = None;
    let mut row_groups = None;
    // The row groups, when they come before the schema they need.
    let mut deferred_row_groups = None;
    let mut key_value_metadata = None;
    let mut created_by = None;
    let mut column_orders = None;

    let mut fields = Fields::default();
    while let Some(f) = fields.next(&mut r).map_err(footer_error)? {
        match (f.id, f.ty) {
            (FIELD_FM_VERSION, FieldType::I32) => version = Some(r.i32().map_err(footer_error)?),
            (FIELD_FM_SCHEMA, FieldType::List) => schema = Some(read_schema(&mut r, buf.len())?),
            (FIELD_FM_NUM_ROWS, FieldType::I64) => num_rows = Some(r.i64().map_err(footer_error)?),
            // The schema cannot change after the row groups are decoded
            // against it: a field cannot occur twice.
            (FIELD_FM_ROW_GROUPS, FieldType::List) => match &schema {
                Some(schema) => row_groups = Some(read_row_groups(&mut r, schema, options)?),
                None => {
                    let start = r.as_slice();
                    ColumnChunkSkipper::new()
                        .skip_row_groups_raw(&mut r)
                        .map_err(footer_error)?;
                    deferred_row_groups = Some(&start[..start.len() - r.remaining()]);
                }
            },
            (FIELD_FM_KEY_VALUE_METADATA, FieldType::List) => {
                key_value_metadata = Some(read_key_values(&mut r).map_err(footer_error)?);
            }
            (FIELD_FM_CREATED_BY, FieldType::Binary) => {
                created_by = Some(lossy_string(r.binary().map_err(footer_error)?));
            }
            (FIELD_FM_COLUMN_ORDERS, FieldType::List) => {
                let orders = read_list(&mut r, ElementType::Struct, 1, read_column_order);
                column_orders = Some(orders.map_err(footer_error)?);
            }
            _ => r.skip(f.ty).map_err(footer_error)?,
        }
    }

    let missing = |name| footer_error(ThriftError::MissingField(name));
    let version = version.ok_or_else(|| missing("FileMetaData.version"))?;
    let schema = schema.ok_or_else(|| missing("FileMetaData.schema"))?;
    let num_rows = num_rows.ok_or_else(|| missing("FileMetaData.num_rows"))?;
    let row_groups = match (row_groups, deferred_row_groups) {
        (Some(row_groups), _) => row_groups,
        (None, Some(bytes)) => read_row_groups(&mut Decoder::new(bytes), &schema, options)?,
        (None, None) => return Err(missing("FileMetaData.row_groups")),
    };
    let column_orders = column_orders
        .map(|orders| resolve_column_orders(orders, &schema))
        .transpose()?;

    let properties = FileProperties::new(
        version,
        num_rows,
        created_by,
        key_value_metadata,
        column_orders,
    );
    Ok(DecodedFooter::new(properties, schema, row_groups.into()))
}

/// Lightweight file-level summary decoded from a Thrift `FileMetaData` footer
/// without parsing its schema, column orders, or row-group contents.
///
/// Returned by [`decode_file_summary`], which reads the format version, total
/// row count, row-group count, `created_by`, and key-value metadata while
/// skipping `row_groups` in place via [`ColumnChunkSkipper`]. Useful for
/// inspecting file counts or embedded key-value metadata on wide footers
/// without allocating [`SchemaDescriptor`] or [`crate::metadata::RowGroupMetadata`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSummary {
    version: i32,
    num_rows: i64,
    num_row_groups: usize,
    created_by: Option<String>,
    key_value_metadata: Option<Vec<KeyValue>>,
}

impl FileSummary {
    /// A file summary of these fields.
    pub fn new(
        version: i32,
        num_rows: i64,
        num_row_groups: usize,
        created_by: Option<String>,
        key_value_metadata: Option<Vec<KeyValue>>,
    ) -> Self {
        Self {
            version,
            num_rows,
            num_row_groups,
            created_by,
            key_value_metadata,
        }
    }

    /// The format version.
    #[inline]
    pub const fn version(&self) -> i32 {
        self.version
    }

    /// The number of rows of the file.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// The number of row groups.
    #[inline]
    pub const fn num_row_groups(&self) -> usize {
        self.num_row_groups
    }

    /// The application that wrote the file.
    #[inline]
    pub fn created_by(&self) -> Option<&str> {
        self.created_by.as_deref()
    }

    /// The key-value metadata.
    #[inline]
    pub fn key_value_metadata(&self) -> Option<&[KeyValue]> {
        self.key_value_metadata.as_deref()
    }
}

/// Decodes the fields of the Thrift `FileMetaData` that do not need the
/// schema; the schema and column orders are skipped without allocating, and
/// `row_groups` is skipped with [`ColumnChunkSkipper`].
pub fn decode_file_summary(buf: &[u8]) -> Result<FileSummary> {
    file_summary(&mut Decoder::new(buf)).map_err(footer_error)
}

fn file_summary(r: &mut Decoder<'_>) -> DecodeResult<FileSummary> {
    const REQUIRED: [&str; 3] = [
        "FileMetaData.version",
        "FileMetaData.num_rows",
        "FileMetaData.row_groups",
    ];
    let mut summary = FileSummary {
        version: 0,
        num_rows: 0,
        num_row_groups: 0,
        created_by: None,
        key_value_metadata: None,
    };
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_FM_VERSION, FieldType::I32) => {
                summary.version = r.i32()?;
                seen |= 1;
            }
            (FIELD_FM_NUM_ROWS, FieldType::I64) => {
                summary.num_rows = r.i64()?;
                seen |= 2;
            }
            (FIELD_FM_ROW_GROUPS, FieldType::List) => {
                summary.num_row_groups = ColumnChunkSkipper::new().skip_row_groups(r)?;
                seen |= 4;
            }
            (FIELD_FM_KEY_VALUE_METADATA, FieldType::List) => {
                summary.key_value_metadata = Some(read_key_values(r)?);
            }
            (FIELD_FM_CREATED_BY, FieldType::Binary) => {
                summary.created_by = Some(lossy_string(r.binary()?));
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(summary)
}

pub(super) fn read_key_values(r: &mut Decoder<'_>) -> DecodeResult<Vec<KeyValue>> {
    read_list(r, ElementType::Struct, MIN_KEY_VALUE_LEN, |r| {
        let (mut key, mut value) = (None, None);
        let mut fields = Fields::default();
        while let Some(f) = fields.next(r)? {
            match (f.id, f.ty) {
                (FIELD_KV_KEY, FieldType::Binary) => key = Some(lossy_string(r.binary()?)),
                (FIELD_KV_VALUE, FieldType::Binary) => value = Some(lossy_string(r.binary()?)),
                _ => r.skip(f.ty)?,
            }
        }
        let key = key.ok_or(ThriftError::MissingField("KeyValue.key"))?;
        Ok(KeyValue { key, value })
    })
}

/// Reads a `ColumnOrder` union; the sort order of `TYPE_ORDER` is set later
/// from the schema. The first member counts; an empty union or an unknown
/// member is [`ColumnOrder::_Unknown`].
pub(super) fn read_column_order(r: &mut Decoder<'_>) -> DecodeResult<ColumnOrder> {
    // Fast path for the standard `TypeDefinedOrder {}` union (`0x1c 0x00 0x00`).
    if r.as_slice().first_chunk::<3>() == Some(&[0x1c, 0x00, 0x00]) {
        let _ = r.take(3);
        return Ok(ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED));
    }
    let mut order = None;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        let member = match (f.id, f.ty) {
            (FIELD_CO_TYPE_DEFINED, FieldType::Struct) => {
                ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)
            }
            (FIELD_CO_IEEE_754, FieldType::Struct) => ColumnOrder::IEEE_754_TOTAL_ORDER,
            (FIELD_CO_INT96, FieldType::Struct) => ColumnOrder::INT96_TIMESTAMP_ORDER,
            _ => ColumnOrder::_Unknown,
        };
        r.skip(f.ty)?;
        order.get_or_insert(member);
    }
    Ok(order.unwrap_or(ColumnOrder::_Unknown))
}

/// Checks that there is a column order per leaf and sets the sort order of
/// each `TYPE_ORDER` from the leaf's types.
pub(super) fn resolve_column_orders(
    mut orders: Vec<ColumnOrder>,
    schema: &SchemaDescriptor,
) -> Result<Vec<ColumnOrder>> {
    if orders.len() != schema.num_columns() {
        return Err(ParquetError::general_fmt(format_args!(
            "Parquet footer: Column order length mismatch: {} column orders for {} columns",
            orders.len(),
            schema.num_columns()
        )));
    }
    for (order, leaf) in orders.iter_mut().zip(schema.columns()) {
        if let ColumnOrder::TYPE_DEFINED_ORDER(_) = order {
            *order = ColumnOrder::TYPE_DEFINED_ORDER(ColumnOrder::sort_order_for_type(
                leaf.logical_type(),
                leaf.converted_type(),
                leaf.physical_type(),
                true,
            ));
        }
    }
    Ok(orders)
}
