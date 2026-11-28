//! Where a column chunk is in the file, from its footer metadata, which is
//! untrusted and, for some writers, wrong.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ColumnChunkMetaData;

/// The bytes Arrow C++ and ClickHouse add to the chunk of an old parquet-mr
/// file for the dictionary page header its size leaves out (PARQUET-816):
/// more than any dictionary page header takes.
const PARQUET_816_PADDING: u64 = 100;

/// Whether the writer `created_by` is a parquet-mr before 1.2.9, whose
/// chunk sizes leave out the dictionary page header (PARQUET-816,
/// IMPALA-694).
///
/// `created_by` is `<application> version <major>.<minor>.<patch>[...]
/// [(build <name>)]`; this parses it as Arrow C++'s `ApplicationVersion`
/// does: a missing or unreadable version part counts as 0, so a bare
/// `parquet-mr` is old.
pub(crate) fn needs_parquet_816_padding(created_by: Option<&str>) -> bool {
    let Some(created_by) = created_by else {
        return false;
    };
    let (application, version) = match created_by.find(" version ") {
        Some(at) => (&created_by[..at], &created_by[at + " version ".len()..]),
        None => (created_by, ""),
    };
    if application.trim() != "parquet-mr" {
        return false;
    }
    let version = version.trim_start();
    let version = version.split(" (").next().unwrap_or_default();
    let mut parts = version.split('.').map(|part| {
        let digits = part.bytes().take_while(u8::is_ascii_digit).count();
        part[..digits].parse::<u64>().unwrap_or(0)
    });
    let mut next = || parts.next().unwrap_or(0);
    (next(), next(), next()) < (1, 2, 9)
}

/// The byte range of the column chunk `meta` in a file of `file_size`
/// bytes, checked against it, before any [`pad_range`].
///
/// It starts at the dictionary page if `dictionary_page_offset` is greater
/// than 0 and less than `data_page_offset`, and at the first data page
/// otherwise (writers put 0 there, or garbage, for no dictionary); it is
/// `total_compressed_size` long. `file_offset` is never read: writers
/// disagree on what it means.
///
/// Fails on a negative offset or size, an empty chunk, an end that
/// overflows or lies past the end of the file, and a chunk in another file
/// (`file_path`), which is [`ParquetError::NYI`].
pub(crate) fn chunk_range(meta: &ColumnChunkMetaData, file_size: u64) -> Result<Range<u64>> {
    if meta.file_path.as_deref().is_some_and(|p| !p.is_empty()) {
        return crate::nyi("Reading column chunks in other files (ColumnChunk.file_path)");
    }
    let data = meta.data_page_offset;
    let start = match meta.dictionary_page_offset {
        Some(dictionary) if dictionary > 0 && dictionary < data => dictionary,
        _ => data,
    };
    let invalid = |what: &str| {
        ParquetError::General(format!(
            "Invalid column chunk metadata: {what} (data page offset {data}, dictionary page \
             offset {:?}, compressed size {})",
            meta.dictionary_page_offset, meta.total_compressed_size
        ))
    };
    let start = u64::try_from(start).map_err(|_| invalid("a negative offset"))?;
    let len = u64::try_from(meta.total_compressed_size).map_err(|_| invalid("a negative size"))?;
    if len == 0 {
        return Err(invalid(&format!("no bytes for {} values", meta.num_values)));
    }
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("an end past 2^64"))?;
    if end > file_size {
        return Err(invalid(&format!(
            "the chunk ends at {end}, past the end of the {file_size}-byte file"
        )));
    }
    Ok(start..end)
}

/// `range`, a [`chunk_range`], padded by [`PARQUET_816_PADDING`] bytes for
/// an old parquet-mr file, as far as the file of `file_size` bytes goes.
pub(crate) fn pad_range(range: Range<u64>, file_size: u64) -> Range<u64> {
    let end = range
        .end
        .saturating_add(PARQUET_816_PADDING)
        .min(file_size)
        .max(range.end);
    range.start..end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parquet_816_writers() {
        for (created_by, old) in [
            (None, false),
            (Some(""), false),
            (Some("parquet-mr"), true),
            (Some("parquet-mr version 1.2.8"), true),
            (Some("parquet-mr version 1.2.8 (build abc)"), true),
            (Some("  parquet-mr   version   1.1.0"), true),
            (Some("parquet-mr version 1.2.9"), false),
            (Some("parquet-mr version 1.2.10-SNAPSHOT"), false),
            (Some("parquet-mr version 1.10.1 (build a89df8f)"), false),
            (Some("parquet-mr version 2"), false),
            (Some("parquet-mr version 1.2"), true),
            (Some("parquet-mr version x.y"), true),
            (Some("parquet-cpp version 1.0.0"), false),
            (Some("parquet-rs version 1.0.0"), false),
            (Some("impala version 1.2.0"), false),
        ] {
            assert_eq!(needs_parquet_816_padding(created_by), old, "{created_by:?}");
        }
    }

    fn chunk(data: i64, dictionary: Option<i64>, size: i64) -> ColumnChunkMetaData {
        let mut meta = ColumnChunkMetaData::default();
        meta.data_page_offset = data;
        meta.dictionary_page_offset = dictionary;
        meta.total_compressed_size = size;
        meta
    }

    #[test]
    fn chunk_ranges() {
        let size = 1000;
        let range = |c: &ColumnChunkMetaData| chunk_range(c, size);
        assert_eq!(range(&chunk(100, None, 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(40), 110)).unwrap(), 40..150);
        // A dictionary offset of 0, or not before the data, is not used.
        assert_eq!(range(&chunk(100, Some(0), 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(100), 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(120), 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(-5), 50)).unwrap(), 100..150);
        // Padding, up to the end of the file.
        assert_eq!(pad_range(100..150, size), 100..250);
        assert_eq!(pad_range(900..950, size), 900..1000);
        assert_eq!(pad_range(900..1000, size), 900..1000);
        for bad in [
            chunk(-1, None, 10),
            chunk(10, None, -1),
            chunk(900, None, 101),
            chunk(i64::MAX, None, i64::MAX),
            chunk(1000, None, 1),
            // Empty: checked before any padding would make it 100 bytes.
            chunk(0, None, 0),
            chunk(100, None, 0),
            chunk(100, Some(40), 0),
        ] {
            assert!(range(&bad).is_err(), "{bad:?}");
        }
        let e = range(&chunk(100, None, 0)).unwrap_err();
        assert!(e.to_string().contains("no bytes"), "{e}");
        let mut elsewhere = chunk(100, None, 50);
        elsewhere.file_path = Some("other.parquet".into());
        let e = range(&elsewhere).unwrap_err();
        assert!(matches!(e, ParquetError::NYI(_)), "{e}");
    }
}
