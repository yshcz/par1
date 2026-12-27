//! Reading a corpus of real Parquet files: every file under the directory
//! named by `PAR1_PARQUET_CORPUS` (recursively, the files ending in
//! `.parquet`, any case) of at most 32 MB is read whole, batch by batch, by
//! [`ParquetReader`] and by arrow-rs's `ParquetRecordBatchReader`, both from a
//! `File` with the same batch size, and the rows compared as they come.
//!
//! Each file is classified: equal, both failed, par1 NYI (grouped by the
//! message), failed in arrow-rs only, failed in par1 only, different data.
//! The table is printed. A file of par1 only failing or of different data
//! must be listed, with the reason, in [`PAR1_ONLY_FAILURES`] or
//! [`DIFFERENT_DATA`], and a listed file must have that outcome.
//!
//! Without the variable the test does nothing.

use std::collections::BTreeMap;
use std::fs::File;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use arrow_array::{RecordBatch, RecordBatchReader};
use par1_arrow::reader::{ParquetError, ParquetFile, ParquetReader, ScanOptions};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// The environment variable naming the corpus directory.
const CORPUS_VAR: &str = "PAR1_PARQUET_CORPUS";

/// Files larger than this are not read.
const MAX_FILE_LEN: u64 = 32 << 20;

/// The batch size of both readers.
const BATCH_SIZE: usize = 8192;

/// The files (paths relative to the corpus directory) whose data par1 reads
/// differently from arrow-rs, and why. The paths are those of DuckDB's
/// `data/parquet-testing` and of apache/parquet-testing's `data`.
const DIFFERENT_DATA: &[(&str, &str)] = &[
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

/// The files that par1 fails to read (not with NYI) and arrow-rs reads, and
/// why.
const PAR1_ONLY_FAILURES: &[(&str, &str)] = &[
    // Values par1 refuses where arrow-rs returns wrong ones.
    ("int96_from_spark.parquet", INT96_RANGE),
    ("bug4903.parquet", INT96_RANGE),
    ("int96_out_of_range.parquet", INT96_RANGE),
    (
        "corrupt/int96_nanosecond_subtraction_overflow.parquet",
        INT96_RANGE,
    ),
    ("corrupt/int96_struct_day_infinity.parquet", INT96_RANGE),
    ("corrupt/int96_struct_day_max.parquet", INT96_RANGE),
    ("corrupt/int96_struct_day_out_of_range.parquet", INT96_RANGE),
    ("corrupt/int96_struct_day_zero.parquet", INT96_RANGE),
    // Footers whose row counts are untrusted, and wrong.
    (
        "broken/huge_rg_num_rows.parquet",
        "the row group claims 2^63 - 1 rows and its chunk holds 3 values; a flat chunk must \
         hold one value per row (arrow-rs reads the 3)",
    ),
    (
        "parquet_column_num_values_mismatch.parquet",
        "the chunk claims 0 values for a row group of 8 rows; a flat chunk must hold one value \
         per row (arrow-rs reads the pages)",
    ),
    // Page sequences the format does not allow.
    (
        "corrupt/f1_scratch_buffer_stale_ptr.parquet",
        "a dictionary page after a DELTA_BINARY_PACKED data page; the format puts the dictionary \
         page first, and par1 rejects one after a data page (arrow-rs and DuckDB accept it)",
    ),
    // The footer decoder and the schema conversion (see their corpus tests).
    (
        "broken/deep_schema.parquet",
        "600 nested structs, deeper than MAX_NESTING_DEPTH (DuckDB rejects it too)",
    ),
    (
        "corrupt/variant_shredded_value_not_binary.parquet",
        "par1-format rejects a column chunk whose physical type differs from the schema",
    ),
];

/// The reason of the INT96 entries of [`PAR1_ONLY_FAILURES`].
const INT96_RANGE: &str = "an INT96 timestamp outside the range of Timestamp(Nanosecond) (1677-2262) is an error; arrow-rs wraps it to a wrong value";

/// How a reader's read ended.
#[derive(Debug, Clone)]
enum End {
    Done,
    Nyi(String),
    Failed(String),
}

/// What happened to one file.
#[derive(Debug)]
enum Outcome {
    Equal,
    BothFailed { ours: String, theirs: String },
    Nyi(String),
    OnlyTheirsFailed(String),
    OnlyOursFailed(String),
    Different(String),
}

impl Outcome {
    fn kind(&self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::BothFailed { .. } => "both failed",
            Self::Nyi(_) => "par1 NYI",
            Self::OnlyTheirsFailed(_) => "failed in arrow-rs only",
            Self::OnlyOursFailed(_) => "failed in par1 only",
            Self::Different(_) => "different data",
        }
    }
}

fn ours_end(e: ParquetError) -> End {
    match e.kind() {
        par1_arrow::reader::ParquetErrorKind::NYI(m) => End::Nyi(m.clone().into_owned()),
        _ => End::Failed(e.to_string()),
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    let message = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default();
    format!("panic: {message}")
}

/// One reader's batches, and the rows of the current one not compared yet.
struct Stream {
    next: Box<dyn FnMut() -> Option<Result<RecordBatch, End>>>,
    batch: Option<RecordBatch>,
    at: usize,
    end: Option<End>,
}

impl Stream {
    fn new(next: Box<dyn FnMut() -> Option<Result<RecordBatch, End>>>) -> Self {
        Self {
            next,
            batch: None,
            at: 0,
            end: None,
        }
    }

    fn ended(end: End) -> Self {
        Self {
            next: Box::new(|| None),
            batch: None,
            at: 0,
            end: Some(end),
        }
    }

    /// Makes the current batch one with rows left, unless the read ended.
    fn fill(&mut self) {
        while self.end.is_none() && self.rows_left() == 0 {
            match (self.next)() {
                None => self.end = Some(End::Done),
                Some(Ok(batch)) => {
                    self.batch = Some(batch);
                    self.at = 0;
                }
                Some(Err(end)) => self.end = Some(end),
            }
        }
    }

    fn rows_left(&self) -> usize {
        self.batch.as_ref().map_or(0, |b| b.num_rows() - self.at)
    }

    /// Reads to the end, and returns how it ended.
    fn drain(&mut self) -> End {
        loop {
            self.batch = None;
            self.fill();
            if let Some(end) = &self.end {
                return end.clone();
            }
        }
    }
}

fn ours(path: &Path) -> (Option<arrow_schema::SchemaRef>, Stream) {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) => return (None, Stream::ended(End::Failed(e.to_string()))),
    };
    let metadata = match ParquetFile::open(&file, Default::default()) {
        Ok(metadata) => metadata,
        Err(e) => return (None, Stream::ended(ours_end(e))),
    };
    let reader = metadata
        .scan(ScanOptions::new().with_batch_size(BATCH_SIZE))
        .map(|r| r.into_reader(file));
    let mut reader: ParquetReader<File> = match reader {
        Ok(reader) => reader,
        Err(e) => return (None, Stream::ended(ours_end(e))),
    };
    let schema = std::sync::Arc::clone(reader.schema());
    let next = move || reader.next().map(|r| r.map_err(ours_end));
    (Some(schema), Stream::new(Box::new(next)))
}

fn theirs(path: &Path) -> (Option<arrow_schema::SchemaRef>, Stream) {
    let built = catch_unwind(AssertUnwindSafe(|| {
        let file = File::open(path).map_err(|e| e.to_string())?;
        ParquetRecordBatchReaderBuilder::try_new(file)
            .and_then(|b| b.with_batch_size(BATCH_SIZE).build())
            .map_err(|e| e.to_string())
    }));
    let mut reader = match built {
        Ok(Ok(reader)) => reader,
        Ok(Err(e)) => return (None, Stream::ended(End::Failed(e))),
        Err(panic) => return (None, Stream::ended(End::Failed(panic_message(&*panic)))),
    };
    let schema = reader.schema();
    let mut panicked = false;
    let next = move || {
        if panicked {
            return None;
        }
        match catch_unwind(AssertUnwindSafe(|| reader.next())) {
            Ok(next) => next.map(|r| r.map_err(|e| End::Failed(e.to_string()))),
            Err(panic) => {
                panicked = true;
                Some(Err(End::Failed(panic_message(&*panic))))
            }
        }
    };
    (Some(schema), Stream::new(Box::new(next)))
}

fn outcome(path: &Path) -> Outcome {
    let (our_schema, mut ours) = ours(path);
    let (their_schema, mut theirs) = theirs(path);
    if let (Some(a), Some(b)) = (&our_schema, &their_schema)
        && a.fields() != b.fields()
    {
        return Outcome::Different(format!(
            "schemas: par1 {:?}, arrow-rs {:?}",
            a.fields(),
            b.fields()
        ));
    }
    let mut row = 0;
    loop {
        ours.fill();
        theirs.fill();
        let (left, right) = (ours.rows_left(), theirs.rows_left());
        if left == 0 || right == 0 {
            break;
        }
        let n = left.min(right);
        let (Some(a), Some(b)) = (&ours.batch, &theirs.batch) else {
            break;
        };
        for c in 0..a.num_columns().max(b.num_columns()) {
            let (Some(x), Some(y)) = (a.columns().get(c), b.columns().get(c)) else {
                return Outcome::Different(format!("column count at row {row}"));
            };
            if x.slice(ours.at, n).as_ref() != y.slice(theirs.at, n).as_ref() {
                return Outcome::Different(format!(
                    "column {c} ({}) at rows {row}..{}",
                    a.schema().field(c).name(),
                    row + n
                ));
            }
        }
        ours.at += n;
        theirs.at += n;
        row += n;
    }
    // One side ended; see how the other does.
    let our_end = ours.drain();
    let their_end = theirs.drain();
    match (our_end, their_end) {
        (End::Nyi(m), _) => Outcome::Nyi(m),
        (End::Done, End::Done) => {
            if ours.rows_left() + theirs.rows_left() > 0 {
                Outcome::Different(format!("row counts, after {row} rows"))
            } else {
                Outcome::Equal
            }
        }
        (End::Failed(ours), End::Failed(theirs) | End::Nyi(theirs)) => {
            Outcome::BothFailed { ours, theirs }
        }
        (End::Done, End::Failed(e) | End::Nyi(e)) => Outcome::OnlyTheirsFailed(e),
        (End::Failed(e), End::Done) => {
            Outcome::OnlyOursFailed(format!("{e} (after {row} equal rows)"))
        }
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

/// An NYI message without the names of columns, for grouping.
fn nyi_group(message: &str) -> String {
    let mut out = String::new();
    let mut quoted = false;
    for c in message.chars() {
        match (c, quoted) {
            ('"', false) => {
                quoted = true;
                out.push_str("\"…\"");
            }
            ('"', true) => quoted = false,
            (c, false) => out.push(c),
            (_, true) => {}
        }
    }
    out
}

#[test]
fn corpus_reads_match_arrow_rs() {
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

    let different: BTreeMap<&str, &str> = DIFFERENT_DATA.iter().copied().collect();
    let only_ours: BTreeMap<&str, &str> = PAR1_ONLY_FAILURES.iter().copied().collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut nyi: BTreeMap<String, usize> = BTreeMap::new();
    let mut unexpected = Vec::new();
    let mut skipped = 0;
    for path in &files {
        if std::fs::metadata(path).map_or(true, |m| m.len() > MAX_FILE_LEN) {
            skipped += 1;
            continue;
        }
        let name = path
            .strip_prefix(&dir)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        if std::env::var_os("PAR1_CORPUS_TRACE").is_some() {
            eprintln!("reading {name}");
        }
        // A deep schema takes arrow-rs deep into recursion.
        let owned = path.clone();
        let outcome = std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(move || outcome(&owned))
            .unwrap()
            .join()
            .unwrap();
        let kind = outcome.kind();
        *counts.entry(kind).or_default() += 1;
        let listed = match &outcome {
            Outcome::Different(_) => different.get(name.as_str()),
            Outcome::OnlyOursFailed(_) => only_ours.get(name.as_str()),
            _ => None,
        };
        match &outcome {
            Outcome::Nyi(m) => *nyi.entry(nyi_group(m)).or_default() += 1,
            Outcome::Different(what) | Outcome::OnlyOursFailed(what) => match listed {
                Some(reason) => eprintln!("{kind} (listed: {reason}): {name}"),
                None => {
                    eprintln!("{kind}: {name}: {what}");
                    unexpected.push(name.clone());
                }
            },
            Outcome::OnlyTheirsFailed(e) => eprintln!("{kind}: {name}: {e}"),
            Outcome::BothFailed { ours, theirs } => {
                eprintln!("{kind}: {name}: par1 {ours}; arrow-rs {theirs}");
            }
            Outcome::Equal => {}
        }
        let is_listed =
            different.contains_key(name.as_str()) || only_ours.contains_key(name.as_str());
        if is_listed && listed.is_none() {
            eprintln!("listed but {kind}: {name}");
            unexpected.push(name);
        }
    }

    eprintln!(
        "\n{} files, {skipped} larger than 32 MB not read",
        files.len()
    );
    eprintln!("| outcome | files |\n| --- | --- |");
    for (kind, count) in &counts {
        eprintln!("| {kind} | {count} |");
    }
    eprintln!("\n| NYI | files |\n| --- | --- |");
    for (message, count) in &nyi {
        eprintln!("| {message} | {count} |");
    }
    assert!(
        unexpected.is_empty(),
        "unexpected outcomes for {} files: {unexpected:?}",
        unexpected.len()
    );
}
