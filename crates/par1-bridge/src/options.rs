//! Conversion of host option names into Parquet settings.
//!
//! A binding can accept options in the spelling customary for its language.
//! For example, [`parse_field_matching`] treats `"field-id"` and `"FIELD_ID"`
//! as the same request to match fields by ID. The parsers ignore ASCII case
//! and accept either hyphens or underscores between words.
//!
//! Some options depend on other choices. [`parse_compression`] checks the
//! level against the selected codec, so a level supplied for Snappy produces
//! an [invalid input error](crate::ErrorCode::InvalidInput). Parsing a codec
//! name is independent of feature selection. Reading or writing compressed
//! data still requires the corresponding codec feature.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use par1_io::IoHints;
use par1_ir::schema::FieldMatching;
#[cfg(feature = "reader")]
use par1_reader::{FetchPolicy, FooterMode, PageIndexPolicy, Utf8Mode};
#[cfg(feature = "writer")]
use par1_writer::{DataPageVersion, StatisticsLevel};

use crate::schema::normalize_ascii_token;

/// Parses a compression codec name and optional compression level.
///
/// Recognized names: `"uncompressed"` / `"none"`, `"snappy"`, `"gzip"`,
/// `"brotli"`, `"lz4"` / `"lz4-raw"` (mapped to [`Compression::LZ4_RAW`]),
/// `"lz4-hadoop"` (legacy Hadoop [`Compression::LZ4`]), and `"zstd"`. When
/// `level` is `None`, codecs that carry a level (`gzip`, `brotli`, `zstd`) use
/// their default level. Passing `Some(_)` for codecs without levels returns
/// `InvalidInput`.
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unknown codec names, unexpected levels, or out-of-range levels.
pub fn parse_compression(name: &str, level: Option<i32>) -> Result<Compression> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some(token @ ("uncompressed" | "none" | "snappy" | "lz4" | "lz4-raw" | "lz4-hadoop")) => {
            if let Some(lvl) = level {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Compression codec {name:?} does not accept a compression level (got {lvl})"
                )));
            }
            Ok(match token {
                "uncompressed" | "none" => Compression::UNCOMPRESSED,
                "snappy" => Compression::SNAPPY,
                "lz4" | "lz4-raw" => Compression::LZ4_RAW,
                "lz4-hadoop" => Compression::LZ4,
                _ => unreachable!(),
            })
        }
        Some("gzip") => Ok(Compression::GZIP(parse_u32_level(
            "gzip",
            level,
            GzipLevel::try_new,
        )?)),
        Some("brotli") => Ok(Compression::BROTLI(parse_u32_level(
            "brotli",
            level,
            BrotliLevel::try_new,
        )?)),
        Some("zstd") => {
            let lvl = match level {
                Some(raw) => ZstdLevel::try_new(raw).map_err(|_| {
                    ParquetError::invalid_input_fmt(format_args!(
                        "Invalid zstd compression level {raw}: out of supported range"
                    ))
                })?,
                None => ZstdLevel::default(),
            };
            Ok(Compression::ZSTD(lvl))
        }
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown compression codec {name:?}"
        ))),
    }
}

fn parse_u32_level<T: Default>(
    codec: &str,
    level: Option<i32>,
    try_new: fn(u32) -> Result<T>,
) -> Result<T> {
    let Some(raw) = level else {
        return Ok(T::default());
    };
    let u = u32::try_from(raw).map_err(|_| {
        ParquetError::invalid_input_fmt(format_args!(
            "Invalid {codec} compression level {raw}: must be non-negative"
        ))
    })?;
    try_new(u).map_err(|_| {
        ParquetError::invalid_input_fmt(format_args!(
            "Invalid {codec} compression level {raw}: out of supported range"
        ))
    })
}

/// Parses a Parquet column [`Encoding`] name.
///
/// Recognized names: `"plain"`, `"rle"`, `"delta-binary-packed"`,
/// `"delta-length-byte-array"`, `"delta-byte-array"`, and
/// `"byte-stream-split"`.
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unknown or unsupported encoding names.
pub fn parse_encoding(name: &str) -> Result<Encoding> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("plain") => Ok(Encoding::PLAIN),
        Some("rle") => Ok(Encoding::RLE),
        Some("delta-binary-packed") => Ok(Encoding::DELTA_BINARY_PACKED),
        Some("delta-length-byte-array") => Ok(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        Some("delta-byte-array") => Ok(Encoding::DELTA_BYTE_ARRAY),
        Some("byte-stream-split") => Ok(Encoding::BYTE_STREAM_SPLIT),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown encoding {name:?}"
        ))),
    }
}

/// Parses a [`FieldMatching`] strategy (`"name"`, `"field-id"`, `"position"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized matching modes.
pub fn parse_field_matching(name: &str) -> Result<FieldMatching> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("name") => Ok(FieldMatching::Name),
        Some("field-id") => Ok(FieldMatching::FieldId),
        Some("position") => Ok(FieldMatching::Position),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown field matching mode {name:?}"
        ))),
    }
}

/// Parses an [`IoHints`] preset (`"local"`, `"remote"`, `"in-memory"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized presets.
pub fn parse_io_hints(name: &str) -> Result<IoHints> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("local") => Ok(IoHints::LOCAL),
        Some("remote") => Ok(IoHints::REMOTE),
        Some("in-memory") => Ok(IoHints::IN_MEMORY),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown I/O hints preset {name:?}"
        ))),
    }
}

/// Parses a [`FooterMode`] (`"eager"`, `"lazy"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized footer modes.
#[cfg(feature = "reader")]
pub fn parse_footer_mode(name: &str) -> Result<FooterMode> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("eager") => Ok(FooterMode::Eager),
        Some("lazy") => Ok(FooterMode::Lazy),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown footer mode {name:?}"
        ))),
    }
}

/// Parses a [`PageIndexPolicy`] (`"skip"`, `"optional"`, `"required"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized policies.
#[cfg(feature = "reader")]
pub fn parse_page_index_policy(name: &str) -> Result<PageIndexPolicy> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("skip") => Ok(PageIndexPolicy::Skip),
        Some("optional") => Ok(PageIndexPolicy::Optional),
        Some("required") => Ok(PageIndexPolicy::Required),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown page index policy {name:?}"
        ))),
    }
}

/// Parses a [`FetchPolicy`] (`"adaptive"`, `"eager"`, `"filter-first"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized fetch policies.
#[cfg(feature = "reader")]
pub fn parse_fetch_policy(name: &str) -> Result<FetchPolicy> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("adaptive") => Ok(FetchPolicy::Adaptive),
        Some("eager") => Ok(FetchPolicy::Eager),
        Some("filter-first") => Ok(FetchPolicy::FilterFirst),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown fetch policy {name:?}"
        ))),
    }
}

/// Parses a [`Utf8Mode`] (`"strict"`, `"replace"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized UTF-8 modes.
#[cfg(feature = "reader")]
pub fn parse_utf8_mode(name: &str) -> Result<Utf8Mode> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("strict") => Ok(Utf8Mode::Strict),
        Some("replace") => Ok(Utf8Mode::Replace),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown UTF-8 mode {name:?}"
        ))),
    }
}

/// Parses a [`DataPageVersion`] (`"v1"` / `"1"`, `"v2"` / `"2"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized data page versions.
#[cfg(feature = "writer")]
pub fn parse_data_page_version(name: &str) -> Result<DataPageVersion> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("v1" | "1") => Ok(DataPageVersion::V1),
        Some("v2" | "2") => Ok(DataPageVersion::V2),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown data page version {name:?}"
        ))),
    }
}

/// Parses a [`StatisticsLevel`] (`"none"`, `"chunk"`, `"page"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized statistics levels.
#[cfg(feature = "writer")]
pub fn parse_statistics_level(name: &str) -> Result<StatisticsLevel> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("none") => Ok(StatisticsLevel::None),
        Some("chunk") => Ok(StatisticsLevel::Chunk),
        Some("page") => Ok(StatisticsLevel::Page),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown statistics level {name:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;

    use super::*;

    #[test]
    fn parses_compression_codecs_and_validates_levels() {
        assert_eq!(
            parse_compression("uncompressed", None).unwrap(),
            Compression::UNCOMPRESSED
        );
        assert_eq!(
            parse_compression("none", None).unwrap(),
            Compression::UNCOMPRESSED
        );
        assert_eq!(
            parse_compression("SNAPPY", None).unwrap(),
            Compression::SNAPPY
        );
        assert_eq!(
            parse_compression("lz4", None).unwrap(),
            Compression::LZ4_RAW
        );
        assert_eq!(
            parse_compression("lz4_raw", None).unwrap(),
            Compression::LZ4_RAW
        );
        assert_eq!(
            parse_compression("lz4-hadoop", None).unwrap(),
            Compression::LZ4
        );
        assert_eq!(
            parse_compression("zstd", None).unwrap(),
            Compression::ZSTD(ZstdLevel::default())
        );
        assert_eq!(
            parse_compression("zstd", Some(3)).unwrap(),
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
        );
        assert_eq!(
            parse_compression("gzip", Some(6)).unwrap(),
            Compression::GZIP(GzipLevel::try_new(6).unwrap())
        );
        assert_eq!(
            parse_compression("brotli", Some(4)).unwrap(),
            Compression::BROTLI(BrotliLevel::try_new(4).unwrap())
        );

        for err in [
            parse_compression("snappy", Some(1)).unwrap_err(),
            parse_compression("gzip", Some(-1)).unwrap_err(),
            parse_compression("gzip", Some(99)).unwrap_err(),
            parse_compression("brotli", Some(99)).unwrap_err(),
            parse_compression("zstd", Some(99)).unwrap_err(),
            parse_compression("unknown", None).unwrap_err(),
        ] {
            assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
            assert!(!err.to_string().contains("Parquet error:"));
        }
    }

    #[test]
    fn parses_encodings_matching_and_hints() {
        assert_eq!(
            parse_encoding("delta_binary_packed").unwrap(),
            Encoding::DELTA_BINARY_PACKED
        );
        assert_eq!(
            parse_encoding("byte-stream-split").unwrap(),
            Encoding::BYTE_STREAM_SPLIT
        );
        assert_eq!(
            parse_field_matching("field_id").unwrap(),
            FieldMatching::FieldId
        );
        assert_eq!(parse_io_hints("remote").unwrap(), IoHints::REMOTE);
        assert!(parse_encoding("bogus").is_err());
        assert!(parse_io_hints("cloud").is_err());
    }

    #[cfg(feature = "reader")]
    #[test]
    fn parses_reader_options() {
        assert_eq!(parse_footer_mode("lazy").unwrap(), FooterMode::Lazy);
        assert_eq!(
            parse_page_index_policy("optional").unwrap(),
            PageIndexPolicy::Optional
        );
        assert_eq!(parse_fetch_policy("eager").unwrap(), FetchPolicy::Eager);
        assert_eq!(
            parse_fetch_policy("filter_first").unwrap(),
            FetchPolicy::FilterFirst
        );
        assert!(parse_fetch_policy("row-group").is_err());
        assert_eq!(parse_utf8_mode("replace").unwrap(), Utf8Mode::Replace);
    }

    #[cfg(feature = "writer")]
    #[test]
    fn parses_writer_options() {
        assert_eq!(parse_data_page_version("v2").unwrap(), DataPageVersion::V2);
        assert_eq!(
            parse_statistics_level("page").unwrap(),
            StatisticsLevel::Page
        );
    }
}
