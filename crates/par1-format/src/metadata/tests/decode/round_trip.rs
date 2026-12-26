//! `decode(encode(x))` for random metadata.

use super::*;
use crate::metadata::tests::fixtures::{
    File, Rng, TestStats, footer_of, native_bytes, random_file,
};
use crate::metadata::*;
use crate::statistics::{MinMaxEncoding, Statistics};

/// What the decoded statistics must be, from what `encode_statistics` writes
/// for `spec`.
fn check_statistics(spec: &TestStats, got: &Statistics, what: &str) {
    let fits = |v: Option<u64>| v.filter(|&v| i64::try_from(v).is_ok());
    let written = |v: &Option<Vec<u8>>| v.clone().filter(|_| !spec.deprecated || spec.compatible);
    let (min, max) = (written(&spec.min), written(&spec.max));
    assert_eq!(got.min_bytes(), min.as_deref(), "{what}");
    assert_eq!(got.max_bytes(), max.as_deref(), "{what}");
    assert_eq!(got.null_count(), fits(spec.nulls), "{what}");
    assert_eq!(got.distinct_count(), fits(spec.distinct), "{what}");
    assert_eq!(got.nan_count(), fits(spec.nans), "{what}");
    assert_eq!(
        got.min_is_exact(),
        min.is_some() && spec.min_exact,
        "{what}"
    );
    assert_eq!(
        got.max_is_exact(),
        max.is_some() && spec.max_exact,
        "{what}"
    );
    let any = spec.min.is_some() || spec.max.is_some();
    let new_fields = !spec.deprecated && any;
    let old_fields = spec.compatible && any;
    let expected = if !new_fields {
        MinMaxEncoding::DeprecatedOnly
    } else if old_fields {
        MinMaxEncoding::CurrentAndDeprecated
    } else {
        MinMaxEncoding::Current
    };
    assert_eq!(got.min_max_encoding(), expected, "{what}");
}

/// Checks `footer`, decoded from the native bytes of `file`, against the
/// metadata it was written from (`row_groups`, with the index locations).
fn check_decoded(
    file: &File,
    footer: &DecodedFooter,
    row_groups: &[RowGroupMetadata],
    case: usize,
) {
    let props = footer.properties();
    assert_eq!(props.version(), file.properties.version(), "case {case}");
    assert_eq!(props.num_rows(), file.properties.num_rows(), "case {case}");
    assert_eq!(
        props.created_by(),
        file.properties.created_by(),
        "case {case}"
    );
    assert_eq!(
        props.key_value_metadata(),
        file.properties.key_value_metadata(),
        "case {case}"
    );
    assert!(
        *footer.schema() == *file.schemas.native,
        "case {case}: {:?} != {:?}",
        footer.schema(),
        file.schemas.native
    );
    assert_eq!(
        props.column_orders(),
        file.properties.column_orders(),
        "case {case}"
    );

    assert_eq!(footer.row_groups().len(), row_groups.len(), "case {case}");
    let ordinals = i16::try_from(row_groups.len()).is_ok();
    for (rg, (got, want)) in footer.row_groups().iter().zip(row_groups).enumerate() {
        let (mut got, mut want) = (got.clone(), want.clone());
        let ord = want.ordinal().filter(|_| ordinals);
        want.set_ordinal(ord);
        for (col, (expected, chunk)) in file.chunks[rg].iter().zip(got.chunks()).enumerate() {
            let what = format!("case {case}, row group {rg}, column {col}");
            match (&expected.stats, chunk.statistics()) {
                (Some(spec), Some(stats)) => check_statistics(spec, stats, &what),
                (None, None) => {}
                (spec, stats) => panic!("{what}: {spec:?} read as {stats:?}"),
            }
        }
        got.clear_statistics();
        want.clear_statistics();
        assert_eq!(got, want, "case {case}, row group {rg}");
    }
}

#[test]
fn random_metadata_round_trips() {
    let mut rng = Rng(0x005e_ed0f_0123_4567);
    let skip_all = MetadataOptions::new()
        .with_skip_statistics(true)
        .with_skip_size_statistics(true)
        .with_skip_encoding_stats(true)
        .with_skip_geospatial_statistics(true);
    let (mut chunks, mut column_indexes, mut offset_indexes) = (0, 0, 0);
    for case in 0..500 {
        let file = random_file(&mut rng);
        let (bytes, written) = native_bytes(&file);
        let metadata = footer_of(&bytes);
        let footer = decode_footer(&bytes, &MetadataOptions::new())
            .unwrap_or_else(|e| panic!("case {case}: {e}"));
        let leaves = file.schemas.native.columns();
        let mut row_groups = written.clone();
        for rg in &mut row_groups {
            for (col, leaf) in leaves.iter().enumerate() {
                fit_histograms(&mut rg.column_mut(col), leaf);
            }
        }
        check_decoded(&file, &footer, &row_groups, case);

        // Writing the decoded metadata again gives the same bytes as
        // writing what it should decode to, unless statistics without their
        // min and max claim them exact.
        let lossy = file.chunks.iter().flatten().any(|c| {
            c.stats.as_ref().is_some_and(|s| {
                s.deprecated && !s.compatible && (s.min.is_some() || s.max.is_some())
            })
        });
        let mut expected = metadata.to_vec();
        if row_groups != written {
            expected.clear();
            encode_footer_body(
                &mut expected,
                &file.properties,
                &file.schemas.native,
                &row_groups,
                file.write_path_in_schema,
            )
            .unwrap();
        }
        let mut again = Vec::new();
        encode_footer_body(
            &mut again,
            footer.properties(),
            footer.schema(),
            footer.row_groups(),
            file.write_path_in_schema,
        )
        .unwrap();
        assert!(lossy || again == expected, "case {case}");

        let summary = decode_file_summary(metadata).unwrap();
        assert_eq!(
            summary,
            FileSummary::new(
                file.properties.version(),
                file.properties.num_rows(),
                row_groups.len(),
                file.properties.created_by().map(str::to_owned),
                file.properties
                    .key_value_metadata()
                    .map(<[KeyValue]>::to_vec),
            ),
            "case {case}"
        );

        let skipped = decode_footer_body(metadata, &skip_all).unwrap();
        assert_eq!(skipped.properties(), footer.properties(), "case {case}");
        assert_eq!(skipped.schema(), footer.schema(), "case {case}");
        for (s, full) in skipped.row_groups().iter().zip(footer.row_groups().iter()) {
            let mut want = full.clone();
            want.clear_statistics();
            want.clear_encoding_stats();
            want.clear_size_statistics();
            want.clear_geospatial_statistics();
            assert_eq!(*s, want, "case {case}");
        }

        if file.page_index {
            let decoded_indexes = decode_page_indexes(&footer, &bytes, 0)
                .unwrap_or_else(|e| panic!("case {case}: {e}"));
            for (rg, columns) in file.indexes.iter().enumerate() {
                for (col, indexes) in columns.iter().enumerate() {
                    let ci = decoded_indexes.column_index(rg, col);
                    let want = indexes
                        .column
                        .as_ref()
                        .map(|(n, _)| fitted_column_index(n, &leaves[col]));
                    assert_eq!(ci, want.as_ref(), "case {case}");
                    let oi = decoded_indexes.offset_index(rg, col);
                    assert_eq!(oi, indexes.offset.as_ref().map(|(n, _)| n), "case {case}");
                    column_indexes += usize::from(ci.is_some());
                    offset_indexes += usize::from(oi.is_some());
                }
            }
        }
        chunks += row_groups
            .iter()
            .map(RowGroupMetadata::num_columns)
            .sum::<usize>();
    }
    assert!(
        chunks > 2000 && column_indexes > 300 && offset_indexes > 300,
        "{chunks} chunks, {column_indexes} column indexes, {offset_indexes} offset indexes"
    );
}
