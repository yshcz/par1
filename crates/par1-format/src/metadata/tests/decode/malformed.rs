//! Malformed input: no panic, and allocation bounded by the input.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use super::parquet_files::parquet_files;
use super::thrift_tree::*;
use super::*;
use crate::metadata::tests::fixtures::{Rng, footer_of, native_bytes, random_file};
use crate::metadata::*;
use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use crate::statistics::Statistics;
use crate::thrift::ElementType;
use crate::types::{PhysicalType, Repetition};

/// The peak allocation a decode of `len` bytes may take: the decoded
/// structs are larger than their encoding (a column chunk of 20 bytes is a
/// `ColumnChunkMetadata` of a few hundred), plus a constant.
pub(super) fn allocation_bound(len: usize) -> usize {
    40 * len + 4096
}

/// Feeds `input` to `decoder`, which must not panic, and returns its peak
/// allocation.
fn feed(input: &[u8], what: &str, decoder: &dyn Fn(&[u8])) -> usize {
    let result = catch_unwind(AssertUnwindSafe(|| peak_allocation(|| decoder(input)).1));
    let peak = result.unwrap_or_else(|_| panic!("{what}: panicked on {input:?}"));
    assert!(
        peak <= allocation_bound(input.len()),
        "{what}: {peak} bytes allocated for {} bytes of input",
        input.len()
    );
    peak
}

/// Every prefix of `input` (every one in `PREFIXES` for a long input), and
/// single-byte changes at every position (at most `POSITIONS` of them).
fn mutations(input: &[u8], mut f: impl FnMut(&[u8])) {
    const PREFIXES: usize = 4096;
    const POSITIONS: usize = 600;
    for end in (0..input.len()).step_by(input.len().div_ceil(PREFIXES).max(1)) {
        f(&input[..end]);
    }
    let mut changed = input.to_vec();
    for i in (0..input.len()).step_by(input.len().div_ceil(POSITIONS).max(1)) {
        let original = input[i];
        for v in [
            original ^ 0x01,
            original ^ 0x80,
            original.wrapping_add(1),
            0x00,
            0xff,
        ] {
            changed[i] = v;
            f(&changed);
        }
        changed[i] = original;
    }
}

#[test]
fn malformed_input_never_panics_and_allocation_is_bounded() {
    let mut footers = Vec::new();
    let mut column_indexes = Vec::new();
    let mut offset_indexes = Vec::new();
    let mut collect = |bytes: &[u8]| {
        let md = decode(bytes);
        footers.push(footer_of(bytes).to_vec());
        let leaves = md.footer().schema().columns();
        for rg in md.footer().row_groups().iter().take(2) {
            for (chunk, leaf) in rg.chunks().zip(leaves) {
                if let Some(range) = column_index_range(chunk).unwrap() {
                    column_indexes
                        .push((region(bytes, Some(range)).to_vec(), leaf.physical_type()));
                }
                if let Some(range) = offset_index_range(chunk).unwrap() {
                    offset_indexes.push(region(bytes, Some(range)).to_vec());
                }
            }
        }
    };
    let mut rng = Rng(0xbad_cafe);
    let mut found = 0;
    while found < 6 {
        let file = random_file(&mut rng);
        if file.page_index && file.row_groups.len() >= 2 {
            collect(&native_bytes(&file).0);
            found += 1;
        }
    }
    for file in parquet_files().iter().skip(3).take(2) {
        collect(file);
    }
    eprintln!(
        "corpus: footers of {:?} bytes",
        footers.iter().map(Vec::len).collect::<Vec<_>>()
    );
    // Keep the index corpus small: they are alike.
    column_indexes.truncate(40);
    offset_indexes.truncate(20);

    // The worst ratio of peak allocation to input, of inputs of at least
    // 64 bytes and of at least 1 kB.
    let mut worst = [(0.0f64, 0, 0); 2];
    let mut note = |peak: usize, len: usize| {
        let ratio = peak as f64 / len.max(1) as f64;
        for (w, min_len) in worst.iter_mut().zip([64, 1024]) {
            if len >= min_len && ratio > w.0 {
                *w = (ratio, peak, len);
            }
        }
    };
    let skip = MetadataOptions::new().with_skip_statistics(true);
    for (i, footer) in footers.iter().enumerate() {
        mutations(footer, |input| {
            let peak = feed(input, &format!("footer {i}"), &|b| {
                let _ = decode_footer_body(b, &MetadataOptions::new());
            });
            note(peak, input.len());
            feed(input, &format!("footer summary {i}"), &|b| {
                let _ = decode_file_summary(b);
            });
        });
        feed(footer, &format!("footer {i} without statistics"), &|b| {
            decode_footer_body(b, &skip).unwrap();
        });
    }
    for (i, (index, t)) in column_indexes.iter().enumerate() {
        mutations(index, |input| {
            let peak = feed(input, &format!("column index {i}"), &|b| {
                let _ = decode_column_index(b, *t);
            });
            note(peak, input.len());
        });
    }
    for (i, index) in offset_indexes.iter().enumerate() {
        mutations(index, |input| {
            let peak = feed(input, &format!("offset index {i}"), &|b| {
                let _ = decode_offset_index(b);
            });
            note(peak, input.len());
        });
    }
    for (ratio, peak, len) in worst {
        eprintln!("worst peak allocation: {ratio:.1}x ({peak} bytes for {len} bytes)");
    }
}

/// A footer that claims as many row groups as it has bytes left, each an
/// empty struct, and one that claims as many schema elements.
#[test]
fn counts_cannot_reserve_more_than_the_input_holds() {
    let (props, schema, row_groups) = small_file();
    let mut bytes = Vec::new();
    encode_footer_body(&mut bytes, &props, &schema, &row_groups, true).unwrap();
    let mut tree = parse(&bytes);
    tree.retain(|(id, _)| *id != 4);
    let mut lying = emit(&tree, Quirks::default());
    lying.pop();
    let n = 1 << 20;
    // Field 4 in the long form: it follows field 7.
    lying.extend([0x09, 0x08, 0xfc]);
    varint(&mut lying, n as u64);
    lying.extend(std::iter::repeat_n(0u8, n + 1));
    let (result, peak) = peak_allocation(|| decode_footer_body(&lying, &MetadataOptions::new()));
    assert!(result.unwrap_err().to_string().contains("row group 0"));
    assert!(peak <= 8 * lying.len(), "{peak} bytes for {}", lying.len());

    // 2^20 schema elements of only a name: the root of 2^20 - 1 children,
    // each without a repetition.
    let mut lying = vec![0x29, 0xfc];
    varint(&mut lying, n as u64);
    for i in 0..n {
        lying.extend([0x48, 0x00]);
        if i == 0 {
            lying.push(0x15);
            zigzag(&mut lying, n as i64 - 1);
        }
        lying.push(0);
    }
    let (result, peak) = peak_allocation(|| decode_footer_body(&lying, &MetadataOptions::new()));
    assert!(result.is_err());
    assert!(peak <= 64 * lying.len(), "{peak} bytes for {}", lying.len());
}

/// A `SchemaElement` of `name`, a repetition, a number of children and a
/// physical type.
fn schema_element(
    name: &[u8],
    repetition: Option<i32>,
    children: Option<i32>,
    t: Option<i32>,
) -> V {
    let mut fields = vec![(4, V::Binary(name.to_vec()))];
    if let Some(t) = t {
        fields.push((1, V::I32(t)));
    }
    if let Some(r) = repetition {
        fields.push((3, V::I32(r)));
    }
    if let Some(c) = children {
        fields.push((5, V::I32(c)));
    }
    V::Struct(fields)
}

/// A footer without row groups whose schema is a chain of `depth` required
/// groups named `group` with `leaves` required BOOLEAN leaves named `leaf`
/// at the bottom.
fn chain_footer(depth: usize, leaves: usize, group: &[u8], leaf: &[u8]) -> Vec<u8> {
    let mut schema = vec![schema_element(b"root", None, Some(1), None)];
    for i in 0..depth {
        let children = if i + 1 == depth { leaves } else { 1 };
        schema.push(schema_element(group, Some(0), Some(children as i32), None));
    }
    for _ in 0..leaves {
        schema.push(schema_element(leaf, Some(0), None, Some(0)));
    }
    let tree = vec![
        (1, V::I32(1)),
        (2, V::List(ElementType::Struct, schema)),
        (3, V::I64(0)),
        (4, V::List(ElementType::Struct, Vec::new())),
    ];
    emit(&tree, Quirks::default())
}

/// A schema of a chain of 1000 groups with 50 000 leaves at the bottom
/// would hold 50 000 paths of 1000 names: 2 GB from a footer of 450 kB.
#[test]
fn deep_and_wide_schemas_are_rejected_before_their_paths_are_built() {
    let bytes = chain_footer(1000, 50_000, b"g", b"l");
    let (result, peak) = peak_allocation(|| decode_footer_body(&bytes, &MetadataOptions::new()));
    let err = result.unwrap_err().to_string();
    assert!(err.contains("column paths"), "{err}");
    assert!(peak <= 64 * bytes.len(), "{peak} bytes for {}", bytes.len());

    // Ten leaves of the chain fit in 64 times the footer, and take no
    // more than that and what the rest of the decode takes.
    let bytes = chain_footer(1000, 10, b"g", b"l");
    let (footer, peak) = peak_allocation(|| decode_footer_body(&bytes, &MetadataOptions::new()));
    assert_eq!(footer.unwrap().schema().num_columns(), 10);
    let bound = 64 * bytes.len() + allocation_bound(bytes.len());
    assert!(peak <= bound, "{peak} bytes for {}", bytes.len());
}

/// The reviewer's footer of 28 kB, a chain of 1000 groups with 2600 leaves
/// of one-byte names, used to fit under a floor of 64 MiB and allocated
/// 63 MB.
#[test]
fn the_path_budget_is_a_multiple_of_the_footer() {
    let bytes = chain_footer(1000, 2600, b"", b"x");
    let start = std::time::Instant::now();
    let (result, peak) = peak_allocation(|| decode_footer_body(&bytes, &MetadataOptions::new()));
    eprintln!(
        "deep schema: {} bytes in, peak {peak} bytes, {:?}",
        bytes.len(),
        start.elapsed()
    );
    let err = result.unwrap_err().to_string();
    assert!(err.contains("column paths"), "{err}");
    assert!(
        peak <= allocation_bound(bytes.len()),
        "{peak} bytes for {}",
        bytes.len()
    );
}

/// Real schemas are far from the path budget even without row groups,
/// whose chunks add to the footer: 10 000 flat columns, and 2000 leaves
/// under 5 levels of groups.
#[test]
fn real_schemas_fit_in_the_path_budget() {
    fn leaf(name: String) -> SchemaType {
        PrimitiveType::builder(&name, PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap()
            .into()
    }
    /// The fields of a group at `level`: two groups at levels 1 to 3, one
    /// at level 4, 125 leaves at level 5.
    fn fields(level: usize, leaves: &mut usize) -> Vec<SchemaType> {
        let mut group = |level: usize| {
            let fields = fields(level, leaves);
            GroupType::builder(&format!("g{level}"))
                .with_repetition(Repetition::OPTIONAL)
                .with_fields(fields)
                .build()
                .unwrap()
                .into()
        };
        match level {
            5 => (0..125)
                .map(|_| {
                    *leaves += 1;
                    leaf(format!("f{leaves}"))
                })
                .collect(),
            4 => vec![group(5)],
            _ => vec![group(level + 1), group(level + 1)],
        }
    }
    let flat = (0..10_000).map(|i| leaf(format!("column_{i}"))).collect();
    let nested = fields(0, &mut 0);
    for (what, fields, leaves) in [("flat", flat, 10_000), ("nested", nested, 2000)] {
        let root = GroupType::builder("schema")
            .with_fields(fields)
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let props = FileProperties::new(1, 0, None, None, None);
        let mut bytes = Vec::new();
        encode_footer_body(&mut bytes, &props, &schema, &[], false).unwrap();
        let (footer, peak) =
            peak_allocation(|| decode_footer_body(&bytes, &MetadataOptions::new()));
        let footer = footer.unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(footer.schema().num_columns(), leaves);
        eprintln!(
            "{what}: footer {} bytes, path budget {} bytes, decode peak {peak} bytes",
            bytes.len(),
            64 * bytes.len()
        );
    }
}

#[test]
fn decoded_sizes() {
    // For the report: the expansion of the smallest encodings.
    eprintln!(
        "size_of: ColumnChunkMetadata {}, RowGroupMetadata {}, Statistics {}, SchemaElement {}, PageLocation {}",
        size_of::<ColumnChunkMetadata>(),
        size_of::<RowGroupMetadata>(),
        size_of::<Statistics>(),
        size_of::<crate::schema::SchemaElement<'_>>(),
        size_of::<PageLocation>()
    );
    assert!(size_of::<ColumnChunkMetadata>() < 20 * 30);
}

#[test]
fn zero_row_deep_nested_schema_fits_under_base_path_budget_while_bombs_fail() {
    // Valid 0-row schema: 30 nested 1-char structs wrapping 60 INT32 leaves
    // (~1 kB footer, ~81 kB estimated path cost) must decode cleanly.
    let leaves: Vec<SchemaType> = (0..60)
        .map(|i| {
            PrimitiveType::builder(&format!("c{i}"), PhysicalType::INT32)
                .with_repetition(Repetition::OPTIONAL)
                .build()
                .unwrap()
                .into()
        })
        .collect();
    let mut current: SchemaType = GroupType::builder("a")
        .with_repetition(Repetition::OPTIONAL)
        .with_fields(leaves)
        .build()
        .unwrap()
        .into();
    for _ in 0..29 {
        current = GroupType::builder("a")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![current])
            .build()
            .unwrap()
            .into();
    }
    let root = GroupType::builder("schema")
        .with_fields(vec![current])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let props = FileProperties::new(1, 0, None, None, None);
    let mut valid_bytes = Vec::new();
    encode_footer_body(&mut valid_bytes, &props, &schema, &[], false).unwrap();
    assert!(
        valid_bytes.len() < 2048,
        "expected small 0-row footer, got {} bytes",
        valid_bytes.len()
    );
    let footer = decode_footer_body(&valid_bytes, &MetadataOptions::new())
        .expect("0-row 30-deep x 60-leaf schema should decode under base path budget");
    assert_eq!(footer.schema().num_columns(), 60);
    assert_eq!(footer.properties().num_rows(), 0);

    // Small footer exceeding the 1 MiB base floor (300 groups x 200 leaves,
    // ~3.8 kB footer, ~2.4 MiB estimated path cost) is still rejected before
    // constructing leaf paths.
    let small_bomb = chain_footer(300, 200, b"g", b"l");
    assert!(
        small_bomb.len() * 64 < 1024 * 1024,
        "small bomb should exercise the 1 MiB base floor"
    );
    let (result, peak) =
        peak_allocation(|| decode_footer_body(&small_bomb, &MetadataOptions::new()));
    let err = result.unwrap_err().to_string();
    assert!(err.contains("column paths"), "{err}");
    assert!(
        peak <= allocation_bound(small_bomb.len()),
        "{peak} bytes for {}",
        small_bomb.len()
    );
}

/// An oversized `GeospatialStatistics.geospatial_types` list cannot pre-allocate
/// beyond the input size.
#[test]
fn oversized_geospatial_types_list_is_bounded() {
    let (props, schema, row_groups) = small_file();
    let mut bytes = Vec::new();
    encode_footer_body(&mut bytes, &props, &schema, &row_groups, true).unwrap();
    let mut tree = parse(&bytes);
    let meta = column_meta_data(&mut tree, 0, 0);
    // Replace with a minimal geospatial_types list whose raw wire header we
    // patch to declare 1 << 28 elements without matching payload bytes.
    meta.push((
        17,
        V::Struct(vec![(2, V::List(ElementType::I32, vec![V::I32(1); 15]))]),
    ));
    let mut lying = emit(&tree, Quirks::default());
    // Locate the long list header `0xf5, 0x0f` (`len = 15, elem = I32`) inside field 17.
    let pos = lying
        .windows(2)
        .rposition(|w| w == [0xf5, 0x0f])
        .expect("long geospatial_types list header");
    let mut replacement = vec![0xf5];
    varint(&mut replacement, 1u64 << 28);
    lying.splice(pos..pos + 2, replacement);

    let (result, peak) = peak_allocation(|| decode_footer_body(&lying, &MetadataOptions::new()));
    assert!(result.is_err());
    assert!(
        peak <= allocation_bound(lying.len()),
        "{peak} bytes for {}",
        lying.len()
    );
}
