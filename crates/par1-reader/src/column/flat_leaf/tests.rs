use par1_format::types::Encoding;

use super::*;

#[test]
fn null_flat_leaf_counts_only_whole_page_skips() {
    use bytes::Bytes;
    use par1_format::page_header::{DataPageV1Header, write_data_page_v1_header};

    let mut chunk_bytes = Vec::new();
    for _ in 0..3 {
        write_data_page_v1_header(
            &mut chunk_bytes,
            &DataPageV1Header {
                uncompressed_size: 4,
                compressed_size: 4,
                crc: None,
                num_values: 10,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk_bytes.extend_from_slice(&[0u8; 4]);
    }
    let make = || {
        let pages = Pages::new(
            Bytes::from(chunk_bytes.clone()),
            4,
            30,
            None,
            1 << 20,
            false,
        );
        NullFlatLeaf::new(pages, 30)
    };

    // Full read: never increments `pages_skipped`.
    let mut full = make();
    assert_eq!(full.read(30).unwrap().len(), 30);
    assert_eq!(full.take_page_metrics(), PageMetrics::default());

    // Partial skip of first page (< 10 rows) then read: still 0 skipped pages.
    let mut partial = make();
    assert_eq!(partial.skip(5).unwrap(), 5);
    assert_eq!(partial.read(25).unwrap().len(), 25);
    assert_eq!(partial.take_page_metrics(), PageMetrics::default());

    // Skip 23 rows: skips pages 0 and 1 whole (2 skipped), partially skips page 2.
    let mut whole = make();
    assert_eq!(whole.skip(23).unwrap(), 23);
    let m = whole.take_page_metrics();
    assert_eq!((m.pages_decompressed, m.pages_skipped), (0, 2));
    assert_eq!(whole.read(7).unwrap().len(), 7);
    assert_eq!(whole.take_page_metrics(), PageMetrics::default());
}
