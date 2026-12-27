//! The schema conversion over a corpus of real Parquet files: every file
//! under the directory named by `PAR1_PARQUET_CORPUS` (recursively, the
//! files ending in `.parquet`, any case) has its footer read by
//! `par1_format` and by arrow-rs, and its schema converted by
//! `par1_arrow::schema` and by arrow-rs, with the file's key-value
//! metadata (and so its embedded Arrow schema) and without. Both must fail,
//! or give the same Arrow schemas, except for the files in
//! [`DIFFERENT_ON_PURPOSE`].
//!
//! Only footers are read. Without the variable the test does nothing.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use arrow_schema::Schema;
use par1_arrow::schema::{ArrowSchemaOptions, parquet_to_arrow};
use par1_format::metadata::{MetadataOptions, decode_footer};

/// The environment variable naming the corpus directory.
const CORPUS_VAR: &str = "PAR1_PARQUET_CORPUS";

/// The largest footer read, as a guard against a corrupt length.
const MAX_FOOTER: u64 = 64 << 20;

/// The files (paths relative to the corpus directory) where the two differ
/// on purpose, and why. Checked both ways: a listed file must differ.
const DIFFERENT_ON_PURPOSE: &[(&str, &str)] = &[
    // The conversion.
    (
        "bigdecimal.parquet",
        "BYTE_ARRAY DECIMAL(77, 38): no Arrow decimal holds 77 digits, so the column is \
         Binary; arrow-rs makes Decimal256(77, 38), which Arrow rejects",
    ),
    (
        "corrupt/interval_statistics.parquet",
        "INTERVAL is Interval(MonthDayNano); arrow-rs's DayTime drops the months",
    ),
    (
        "interval_bloom_saturated_main.parquet",
        "INTERVAL is Interval(MonthDayNano); arrow-rs's DayTime drops the months",
    ),
    (
        "interval_bloom_saturated_v2_0.parquet",
        "INTERVAL is Interval(MonthDayNano); arrow-rs's DayTime drops the months",
    ),
    (
        "broken/deep_schema.parquet",
        "600 nested structs, deeper than MAX_NESTING_DEPTH (DuckDB rejects it too)",
    ),
    // The footer readers, before any conversion.
    (
        "empty.parquet",
        "arrow-rs rejects the unknown converted type 24; par1 reads the physical type",
    ),
    (
        "arrow/dict-page-offset-zero.parquet",
        "arrow-rs's footer decoder rejects a list of I16 where it expects I64",
    ),
    // The same file in apache/parquet-testing's `data`.
    (
        "dict-page-offset-zero.parquet",
        "arrow-rs's footer decoder rejects a list of I16 where it expects I64",
    ),
    (
        "flba12_timestamp.parquet",
        "TIMESTAMP on FIXED_LEN_BYTE_ARRAY(12) is a logical type on a physical type the \
         specification read here does not define it for: par1 ignores it as the specification \
         asks and reads FixedSizeBinary(12); arrow-rs rejects the file",
    ),
    (
        "int32_with_uuid_logical_type.parquet",
        "UUID on INT32: par1 ignores the logical type as the specification asks and reads the \
         INT32; arrow-rs rejects the file",
    ),
    (
        "broken/delta_byte_array_length_overflow.parquet",
        "arrow-rs's footer decoder ends with an EOF error; par1-format's reads the footer",
    ),
    (
        "corrupt/variant_shredded_value_not_binary.parquet",
        "par1-format rejects a column chunk whose physical type differs from the schema",
    ),
    (
        "encryption/encrypted_column.parquet",
        "par1-format does not read encrypted column chunks (NYI)",
    ),
    (
        "plaintext_footer_crypto_metadata.parquet",
        "par1-format does not read encrypted column chunks (NYI)",
    ),
    // Geospatial logical types: par1 maps GEOMETRY/GEOGRAPHY to geoarrow.wkb,
    // whereas the parquet dev-dependency does not enable its geospatial feature.
    (
        "broken/geography_out_of_range.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "broken/geoparquet_wrong_geometry_types.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "broken/variant_metadata_geometry.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "corrupt/geometry_add_wkb_type_oob.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/crs-arbitrary-value.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/crs-default.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/crs-geography.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/crs-projjson.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/crs-srid.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/geography-lines.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/geography-points.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/geography-polygons.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/geospatial.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
    (
        "geospatial/geospatial-with-nan.parquet",
        "GEOMETRY/GEOGRAPHY maps to geoarrow.wkb; arrow-rs dev-dependency lacks the geospatial feature",
    ),
];

/// What happened to one file.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "the fields are read by `Debug`, to report an outcome"
)]
enum Outcome {
    Agreed,
    BothFailed {
        ours: String,
        theirs: String,
    },
    Differed {
        ours: Box<Schemas>,
        theirs: Box<Schemas>,
    },
    OnlyOursFailed {
        ours: String,
    },
    OnlyTheirsFailed {
        theirs: String,
    },
}

fn parquet_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            parquet_files(&path, out);
        } else if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
        {
            out.push(path);
        }
    }
}

/// The schemas with and without the key-value metadata.
type Schemas = (Schema, Schema);

/// Our schemas: the footer by `par1_format`, then the conversion.
fn ours(path: &Path) -> Result<Schemas, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    if len < 12 {
        return Err(format!("{len} bytes"));
    }
    let mut tail = [0; 8];
    file.seek(SeekFrom::Start(len - 8))
        .and_then(|_| file.read_exact(&mut tail))
        .map_err(|e| e.to_string())?;
    let metadata_len = u64::from(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
    let footer_len = (metadata_len + 8).min(len).min(MAX_FOOTER);
    let mut footer = vec![0; footer_len as usize];
    file.seek(SeekFrom::Start(len - footer_len))
        .and_then(|_| file.read_exact(&mut footer))
        .map_err(|e| e.to_string())?;
    let metadata =
        decode_footer(&footer, &MetadataOptions::new()).map_err(|e| format!("footer: {e}"))?;
    let convert = |kv| {
        parquet_to_arrow(metadata.schema(), kv, &ArrowSchemaOptions::default())
            .map(|mapping| mapping.schema().as_ref().clone())
            .map_err(|e| format!("conversion: {e}"))
    };
    Ok((
        convert(metadata.properties().key_value_metadata())?,
        convert(None)?,
    ))
}

/// arrow-rs's schemas; a panic is an error.
fn theirs(path: &Path) -> Result<Schemas, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    catch_unwind(AssertUnwindSafe(|| {
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .map_err(|e| format!("footer: {e}"))?;
        let file_metadata = metadata.file_metadata();
        let convert = |kv| {
            parquet::arrow::parquet_to_arrow_schema(file_metadata.schema_descr(), kv)
                .map_err(|e| format!("conversion: {e}"))
        };
        Ok((convert(file_metadata.key_value_metadata())?, convert(None)?))
    }))
    .unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        Err(format!("panic: {message}"))
    })
}

fn outcome(path: &Path) -> Outcome {
    match (ours(path), theirs(path)) {
        (Ok(ours), Ok(theirs)) if ours == theirs => Outcome::Agreed,
        (Ok(ours), Ok(theirs)) => Outcome::Differed {
            ours: Box::new(ours),
            theirs: Box::new(theirs),
        },
        (Err(ours), Err(theirs)) => Outcome::BothFailed { ours, theirs },
        (Err(ours), Ok(_)) => Outcome::OnlyOursFailed { ours },
        (Ok(_), Err(theirs)) => Outcome::OnlyTheirsFailed { theirs },
    }
}

#[test]
fn corpus_schemas_match_arrow_rs() {
    let Some(dir) = std::env::var_os(CORPUS_VAR) else {
        return;
    };
    let dir = PathBuf::from(dir);
    let mut files = Vec::new();
    parquet_files(&dir, &mut files);
    files.sort();
    assert!(
        !files.is_empty(),
        "no .parquet file under {}",
        dir.display()
    );

    let listed: BTreeMap<&str, &str> = DIFFERENT_ON_PURPOSE.iter().copied().collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unexpected = Vec::new();
    for path in &files {
        let name = path
            .strip_prefix(&dir)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let outcome = outcome(path);
        let kind = match &outcome {
            Outcome::Agreed => "agreed",
            Outcome::BothFailed { .. } => "failed in both",
            Outcome::Differed { .. } => "differed",
            Outcome::OnlyOursFailed { .. } => "failed only in par1",
            Outcome::OnlyTheirsFailed { .. } => "failed only in arrow-rs",
        };
        *counts.entry(kind).or_default() += 1;
        let differs = !matches!(outcome, Outcome::Agreed | Outcome::BothFailed { .. });
        match (differs, listed.get(name.as_str())) {
            (true, Some(reason)) => eprintln!("{kind} (on purpose: {reason}): {name}"),
            (true, None) => {
                eprintln!("{kind}: {name}: {outcome:?}");
                unexpected.push(name);
            }
            (false, Some(_)) => {
                eprintln!("listed but {kind}: {name}");
                unexpected.push(name);
            }
            (false, None) => {
                if let Outcome::BothFailed { ours, theirs } = &outcome {
                    eprintln!("{kind}: {name}: par1 {ours}; arrow-rs {theirs}");
                }
            }
        }
    }
    eprintln!("{} files read: {counts:?}", files.len());
    assert!(
        unexpected.is_empty(),
        "unexpected outcomes for {} files: {unexpected:?}",
        unexpected.len()
    );
}
