//! Opening a corpus of real Parquet files: every file under the directory
//! named by `PAR1_PARQUET_CORPUS` (recursively, the files ending in
//! `.parquet`, any case) is opened by [`ParquetFile::open`] from a
//! `File` and by arrow-rs's `ArrowReaderMetadata::load`, with the embedded
//! Arrow schema and without. Both must fail, or give the same Arrow
//! schemas, except for the files in [`DIFFERENT_ON_PURPOSE`]; and no read
//! may end past the end of the file.
//!
//! Only footers are read. Without the variable the test does nothing.

use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use arrow_schema::{Fields, Schema};
use bytes::Bytes;
use par1_arrow::reader::{IoHints, OpenOptions, ParquetFile, ReadAt, SchemaOptions};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};

/// The environment variable naming the corpus directory.
const CORPUS_VAR: &str = "PAR1_PARQUET_CORPUS";

/// The files (paths relative to the corpus directory) where the two differ
/// on purpose, and why. Checked both ways: a listed file must differ.
///
/// The paths are those of DuckDB's `data/parquet-testing` and of
/// apache/parquet-testing's `data`. Every difference is one of the schema
/// conversion or of the footer decoder, which `par1_arrow`'s and
/// `par1_format`'s own corpus tests list too; opening adds none.
const DIFFERENT_ON_PURPOSE: &[(&str, &str)] = &[
    // The schema conversion of `par1_arrow` (see its corpus test).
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
    // The footer readers.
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

/// The schema with the embedded Arrow schema, and the fields without it
/// (arrow-rs then drops the key-value metadata, so only the fields
/// compare).
type Schemas = (Schema, Fields);

/// A file that records a read past its end.
struct Checked {
    file: File,
    size: u64,
    past_end: AtomicBool,
}

impl ReadAt for Checked {
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.size)
    }

    fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
        if range.end > self.size {
            self.past_end.store(true, Ordering::Relaxed);
        }
        self.file.read_at(range)
    }

    fn hints(&self) -> IoHints {
        self.file.hints()
    }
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

fn ours(path: &Path) -> Result<Schemas, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let source = Checked {
        file,
        size,
        past_end: AtomicBool::new(false),
    };
    let with = ParquetFile::open(&source, OpenOptions::default());
    let options =
        OpenOptions::new().with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(false));
    let without = ParquetFile::open(&source, options);
    assert!(
        !source.past_end.load(Ordering::Relaxed),
        "{}: a read past the end",
        path.display()
    );
    let with = with.map_err(|e| e.to_string())?;
    let without = without.map_err(|e| e.to_string())?;
    Ok((
        with.arrow_schema().as_ref().clone(),
        without.arrow_schema().fields().clone(),
    ))
}

/// arrow-rs's schemas; a panic is an error.
fn theirs(path: &Path) -> Result<Schemas, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    catch_unwind(AssertUnwindSafe(|| {
        let load = |skip| {
            ArrowReaderMetadata::load(
                &file,
                ArrowReaderOptions::new().with_skip_arrow_metadata(skip),
            )
            .map_err(|e| e.to_string())
        };
        let with = load(false)?;
        let without = load(true)?;
        Ok((
            with.schema().as_ref().clone(),
            without.schema().fields().clone(),
        ))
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
fn corpus_metadata_matches_arrow_rs() {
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
