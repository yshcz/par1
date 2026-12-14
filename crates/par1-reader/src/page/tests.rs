use par1_compress::{Compressor, Decompressor};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
};
use par1_format::types::{Compression, CompressionCodec, Encoding};

use std::sync::Mutex;

use super::*;

#[test]
fn page_pool_recycles_on_last_drop_and_enforces_fit_bounds() {
    let pool = PagePool::with_limits(4, 2 << 20);
    let mut bytes = Vec::with_capacity(128 << 10);
    bytes.resize(128 << 10, 0xAB);
    let ptr = bytes.as_ptr();
    let cap = bytes.capacity();
    let page = PageBuffer::from_pooled(bytes, 100 << 10, &pool);
    assert_eq!(page.len(), 100 << 10);
    assert_eq!(page.capacity(), cap);
    let pinned = page.bytes();
    assert_eq!(pinned.as_ptr(), ptr);
    assert_eq!(pool.len(), 0);
    drop(page);
    // Still pinned by `pinned` Bytes clone -> must NOT recycle yet.
    assert_eq!(pool.len(), 0);
    drop(pinned);
    assert_eq!(pool.len(), 1);
    assert_eq!(pool.total_bytes(), cap);

    // Fit bound: a tiny 4-byte page must NOT reuse a 128 KiB buffer (> 4 + 64 KiB).
    assert!(pool.acquire(4).is_none());
    // A 110 KiB page fits within 110 KiB + max(110 KiB / 4, 64 KiB) = 174 KiB.
    let recycled = pool.acquire(110 << 10).unwrap();
    assert_eq!(recycled.as_ptr(), ptr);
    assert_eq!(recycled.len(), 128 << 10);
    assert_eq!(pool.len(), 0);
}

#[test]
fn recycle_returns_only_unreferenced_decompressed_bodies() {
    let pool = PagePool::with_limits(4, 1 << 20);
    let pages =
        Pages::new(Bytes::new(), 4, 0, None, 1 << 20, false).with_page_pool(Arc::clone(&pool));

    // A slice of the input owns no allocation of its own
    pages.recycle(PageBuffer::borrowed(Bytes::from(vec![1u8; 64])));
    assert_eq!(pool.len(), 0);

    // Still referenced elsewhere: dropped, never reused under a reader
    let shared = PageBuffer::from_vec(vec![2u8; 96 << 10]);
    let pinned = shared.bytes();
    pages.recycle(shared);
    assert_eq!(pool.len(), 0);
    assert_eq!(&pinned[..4], &[2u8; 4]);

    // Unreferenced: returned with its allocation and initialized length
    let body = vec![3u8; 80 << 10];
    let ptr = body.as_ptr();
    pages.recycle(PageBuffer::from_vec(body));
    assert_eq!(pool.len(), 1);
    let reused = pool.acquire(80 << 10).unwrap();
    assert_eq!(reused.as_ptr(), ptr);
    assert_eq!(reused.len(), 80 << 10);

    // Already pooled: `recycle` drops without copying or double-releasing
    let pooled_buf = PageBuffer::from_pooled(reused, 80 << 10, &pool);
    pages.recycle(pooled_buf);
    assert_eq!(pool.len(), 1);
    let reused_again = pool.acquire(80 << 10).unwrap();
    assert_eq!(reused_again.as_ptr(), ptr);
    assert_eq!(reused_again.len(), 80 << 10);
}

#[test]
fn page_pool_handles_outliving_buffers_and_cross_thread_drop() {
    let pool = PagePool::with_limits(4, 1 << 20);
    let mut v1 = vec![1u8; 80 << 10];
    let ptr1 = v1.as_ptr();
    let p1 = PageBuffer::from_pooled(std::mem::take(&mut v1), 80 << 10, &pool);

    // Cross-thread drop returns buffer safely to live pool.
    let handle = std::thread::spawn(move || drop(p1));
    handle.join().unwrap();
    assert_eq!(pool.len(), 1);
    let reused = pool.acquire(80 << 10).unwrap();
    assert_eq!(reused.as_ptr(), ptr1);

    // Buffer outliving the pool frees cleanly without panic.
    let page = PageBuffer::from_pooled(reused, 40 << 10, &pool);
    drop(pool);
    assert_eq!(page.len(), 40 << 10);
    drop(page);
}

/// A Data Page v2 of `values` PLAIN `INT32`s of a required column,
/// compressed with `codec`, whose header says `is_compressed`.
fn v2_page(values: &[i32], codec: Compression, is_compressed: bool) -> Vec<u8> {
    let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut body = Vec::new();
    match Compressor::try_new(codec).unwrap() {
        Some(mut c) => c.compress(&plain, &mut body).unwrap(),
        None => body.clone_from(&plain),
    }
    let n = u32::try_from(values.len()).unwrap();
    let mut out = Vec::new();
    encode_data_page_v2_header(
        &mut out,
        &DataPageV2Header {
            uncompressed_size: plain.len(),
            compressed_size: body.len(),
            crc: None,
            num_values: n,
            num_nulls: 0,
            num_rows: n,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            is_compressed,
            statistics: None,
        },
    )
    .unwrap();
    out.extend_from_slice(&body);
    out
}

/// The pages of `chunk`, of `num_values` values in `codec`, of at most
/// `max_page_size` bytes.
fn pages(chunk: Vec<u8>, num_values: u64, codec: CompressionCodec, max: usize) -> Pages {
    let decompressor = Decompressor::try_new(codec).unwrap();
    Pages::new(Bytes::from(chunk), 4, num_values, decompressor, max, false)
}

/// The bodies of the data pages of `chunk`, of `num_values` values in
/// `codec`.
fn bodies(
    chunk: Vec<u8>,
    num_values: u64,
    codec: CompressionCodec,
    always: bool,
) -> Result<Vec<Vec<u8>>> {
    let mut pages = pages(chunk, num_values, codec, 1 << 20).with_v2_always_compressed(always);
    let mut out = Vec::new();
    while let Some(page) = pages.next()? {
        if let Page::Data(header) = page {
            out.push(pages.body(&header.body)?.to_vec());
        }
    }
    Ok(out)
}

/// The codecs the crate is built with, as the writer takes them.
fn codecs() -> Vec<Compression> {
    [
        Compression::SNAPPY,
        Compression::GZIP(Default::default()),
        Compression::BROTLI(Default::default()),
        Compression::LZ4,
        Compression::ZSTD(Default::default()),
        Compression::LZ4_RAW,
    ]
    .into_iter()
    .filter(|&c| Decompressor::try_new(c).is_ok())
    .collect()
}

/// `plain` compressed with `codec`.
fn compressed(codec: Compression, plain: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    Compressor::try_new(codec)
        .unwrap()
        .unwrap()
        .compress(plain, &mut out)
        .unwrap();
    out
}

/// A Data Page v1 of `num_values` values, of the body `body` that claims
/// `uncompressed` bytes.
fn v1_page(num_values: u32, body: &[u8], uncompressed: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_data_page_v1_header(
        &mut out,
        &DataPageV1Header {
            uncompressed_size: uncompressed,
            compressed_size: body.len(),
            crc: None,
            num_values,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    out.extend_from_slice(body);
    out
}

/// Finding: a page whose 6 bytes claimed 64 MiB uncompressed was
/// allocated at 64 MiB before the codec's check of the claim rejected
/// it; and a page claiming less than the buffer of the pages before it
/// was zero-filled first. The claim is now checked first, for every
/// codec, and the codec without a bound on its expansion (Brotli) grows
/// the page as its stream fills it.
#[test]
fn claims_are_checked_before_pages_are_allocated_or_filled() {
    let claim = 64 << 20;
    let hostile = [0x1b, 0xff, 0xff, 0x7f, 0x40, 0x02];
    for codec in codecs() {
        let id = CompressionCodec::from(codec);
        // The page alone: no buffer to reuse
        let mut p = pages(v1_page(1, &hostile, claim), 1, id, 1 << 30);
        let Some(Page::Data(header)) = p.next().unwrap() else {
            panic!("{codec:?}: not a data page");
        };
        assert!(p.body(&header.body).is_err(), "{codec:?}");
        assert!(
            p.kept_capacity() <= 64 << 10,
            "{codec:?}: {}",
            p.kept_capacity()
        );

        // After a page of 1 MiB and one of 4 bytes, whose buffer is
        // reused: a claim within it is not zero-filled
        let big = vec![7u8; 1 << 20];
        let chunk = [
            v1_page(1, &compressed(codec, &big), big.len()),
            v1_page(1, &compressed(codec, &[1, 2, 3, 4]), 4),
            v1_page(1, &hostile, 1 << 20),
        ]
        .concat();
        let mut p = pages(chunk, 3, id, 1 << 30);
        for want in [big.len(), 4] {
            let Some(Page::Data(header)) = p.next().unwrap() else {
                panic!("{codec:?}: not a data page");
            };
            assert_eq!(p.body(&header.body).unwrap().len(), want, "{codec:?}");
        }
        let Some(Page::Data(header)) = p.next().unwrap() else {
            panic!("{codec:?}: not a data page");
        };
        let before = p.kept_capacity();
        assert!(p.body(&header.body).is_err(), "{codec:?}");
        let added = p.kept_capacity().saturating_sub(before);
        assert!(added <= 64 << 10, "{codec:?}: {added} bytes allocated");
    }
}

fn plain(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// parquet-cpp before Arrow 3.0 marked the Data Page v2 it compressed
/// as not compressed (ARROW-10353): with the flag its pages decompress,
/// and a page honestly stored uncompressed then fails.
#[cfg(feature = "snap")]
#[test]
fn v2_pages_marked_uncompressed_by_old_parquet_cpp() {
    let values: Vec<i32> = (0..100).map(|i| i % 7).collect();
    let snappy = CompressionCodec::SNAPPY;
    let lying = v2_page(&values, Compression::SNAPPY, false);
    let n = values.len() as u64;
    assert_eq!(
        bodies(lying.clone(), n, snappy, true).unwrap(),
        [plain(&values)]
    );
    // Read as the header says, the body is the Snappy stream.
    let raw = bodies(lying, n, snappy, false).unwrap();
    assert_ne!(raw, [plain(&values)]);

    let honest = v2_page(&values, Compression::UNCOMPRESSED, false);
    assert_eq!(
        bodies(honest.clone(), n, snappy, false).unwrap(),
        [plain(&values)]
    );
    assert!(bodies(honest.clone(), n, snappy, true).is_err());
    // Without a codec the flag changes nothing.
    let none = CompressionCodec::UNCOMPRESSED;
    assert_eq!(bodies(honest, n, none, true).unwrap(), [plain(&values)]);
}

/// The bodies of pages of every size in turn, each decompressed into the
/// buffer of the page before it once that is free (larger, smaller, or
/// with levels in front), are those written, in every codec; and so on
/// every prefix of the chunk, until it errs.
#[test]
fn reused_page_buffers_hold_each_page_exactly() {
    for codec in codecs() {
        reused_page_buffers_of(codec);
    }
}

fn reused_page_buffers_of(codec: Compression) {
    let page = |n: u32, levels: &[u8]| {
        let values: Vec<i32> = (0..n).map(|i| i32::try_from(i * 31 + n).unwrap()).collect();
        let plain = plain(&values);
        let mut body = levels.to_vec();
        body.extend_from_slice(&compressed(codec, &plain));
        let mut out = Vec::new();
        encode_data_page_v2_header(
            &mut out,
            &DataPageV2Header {
                uncompressed_size: levels.len() + plain.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: n,
                num_nulls: 0,
                num_rows: n,
                encoding: Encoding::PLAIN,
                def_levels_byte_len: u32::try_from(levels.len()).unwrap(),
                rep_levels_byte_len: 0,
                is_compressed: true,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&body);
        let mut want = levels.to_vec();
        want.extend_from_slice(&plain);
        (out, want)
    };
    let shapes: [(u32, &[u8]); 6] = [
        (300, &[]),
        (10, &[7, 7, 7]),
        (2000, &[1]),
        (1, &[]),
        (0, &[9, 8]),
        (700, &[5; 40]),
    ];
    let (pages, want): (Vec<_>, Vec<_>) = shapes.iter().map(|&(n, l)| page(n, l)).unzip();
    let rows: u64 = shapes.iter().map(|&(n, _)| u64::from(n)).sum();
    let chunk = pages.concat();
    let id = CompressionCodec::from(codec);
    assert_eq!(
        bodies(chunk.clone(), rows, id, false).unwrap(),
        want,
        "{codec:?}"
    );
    for len in 0..chunk.len() {
        assert!(
            bodies(chunk[..len].to_vec(), rows, id, false).is_err(),
            "{codec:?} {len}"
        );
    }
}

/// A page header of type `page_type` of a body of `len` bytes, holding
/// the struct of a Data Page v1 as well: a future page type may carry
/// the struct of a known one.
fn unknown_page(page_type: i32, len: usize) -> Vec<u8> {
    let mut v1 = Vec::new();
    encode_data_page_v1_header(
        &mut v1,
        &DataPageV1Header {
            uncompressed_size: len,
            compressed_size: len,
            crc: None,
            num_values: 1000,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    // The header starts with the page type, field 1 (an i32, a zigzag
    // varint of one byte for the small types here).
    assert_eq!(v1.first(), Some(&0x15));
    let zigzag = u8::try_from((page_type << 1) ^ (page_type >> 31)).unwrap();
    v1[1] = zigzag;
    v1.extend(std::iter::repeat_n(0xee, len));
    v1
}

#[test]
fn pages_of_unknown_types_and_index_pages_are_skipped() {
    let none = CompressionCodec::UNCOMPRESSED;
    let page = |values: &[i32]| v2_page(values, Compression::UNCOMPRESSED, true);
    let chunk = [
        unknown_page(1, 5),
        page(&[1, 2]),
        unknown_page(9, 0),
        unknown_page(42, 17),
        page(&[3]),
        unknown_page(50, 3),
    ]
    .concat();
    let got = bodies(chunk.clone(), 3, none, false).unwrap();
    assert_eq!(got, [plain(&[1, 2]), plain(&[3])]);
    // A chunk of only skipped pages holds none of its values.
    let only = [unknown_page(42, 3), unknown_page(1, 3)].concat();
    let e = bodies(only, 1, none, false).unwrap_err();
    assert!(
        matches!(e.kind(), par1_format::errors::ParquetErrorKind::EOF(_)),
        "{e}"
    );
    // Every prefix of the chunk: an error or the pages, no panic.
    for len in 0..chunk.len() {
        let _ = bodies(chunk[..len].to_vec(), 3, none, false);
    }
}

#[cfg(feature = "snap")]
fn dict_page(values: &[i32], codec: Compression, crc: Option<u32>) -> Vec<u8> {
    use par1_format::page_header::{DictionaryPageHeader, encode_dictionary_page_header};
    let raw = plain(values);
    let body = match Compressor::try_new(codec).unwrap() {
        Some(mut c) => {
            let mut out = Vec::new();
            c.compress(&raw, &mut out).unwrap();
            out
        }
        None => raw.clone(),
    };
    let crc = crc.or_else(|| Some(crc32fast::hash(&body)));
    let mut out = Vec::new();
    encode_dictionary_page_header(
        &mut out,
        &DictionaryPageHeader {
            uncompressed_size: raw.len(),
            compressed_size: body.len(),
            crc,
            num_values: values.len() as u32,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        },
    )
    .unwrap();
    out.extend_from_slice(&body);
    out
}

#[cfg(feature = "snap")]
fn v1_page_with_crc(
    num_values: u32,
    raw: &[u8],
    codec: Compression,
    crc_override: Option<u32>,
) -> Vec<u8> {
    let body = match Compressor::try_new(codec).unwrap() {
        Some(mut c) => {
            let mut out = Vec::new();
            c.compress(raw, &mut out).unwrap();
            out
        }
        None => raw.to_vec(),
    };
    let crc = crc_override.or_else(|| Some(crc32fast::hash(&body)));
    let mut out = Vec::new();
    encode_data_page_v1_header(
        &mut out,
        &DataPageV1Header {
            uncompressed_size: raw.len(),
            compressed_size: body.len(),
            crc,
            num_values,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    out.extend_from_slice(&body);
    out
}

#[cfg(feature = "snap")]
fn v2_page_with_counts(
    num_values: u32,
    num_nulls: i32,
    num_rows: u32,
    raw: &[u8],
    codec: Compression,
    is_compressed: bool,
    crc_override: Option<u32>,
) -> Vec<u8> {
    use par1_format::thrift::StructEncoder;
    let body = match Compressor::try_new(codec).unwrap() {
        Some(mut c) if is_compressed => {
            let mut out = Vec::new();
            c.compress(raw, &mut out).unwrap();
            out
        }
        _ => raw.to_vec(),
    };
    let crc = crc_override.or_else(|| Some(crc32fast::hash(&body)));
    let mut out = Vec::new();
    let mut w = StructEncoder::new(&mut out);
    // PageType::DATA_PAGE_V2 = 3
    w.i32(1, 3);
    w.i32(2, raw.len() as i32);
    w.i32(3, body.len() as i32);
    if let Some(crc) = crc {
        w.i32(4, crc as i32);
    }
    let mut v2 = w.begin_struct(8);
    v2.i32(1, num_values as i32);
    v2.i32(2, num_nulls);
    v2.i32(3, num_rows as i32);
    v2.i32(4, i32::from(Encoding::PLAIN));
    v2.i32(5, 0);
    v2.i32(6, 0);
    v2.bool(7, is_compressed);
    v2.end();
    w.end();
    out.extend_from_slice(&body);
    out
}

/// Compares contiguous and sparse reads of V1 and V2 chunks with a
/// dictionary prefix containing an `IndexPage`.
#[cfg(feature = "snap")]
#[test]
fn sparse_pages_match_contiguous_v1_v2_reads_with_dictionary_prefix() {
    let chunk_start = 512u64;
    // Repeated column layout: 5 pages with many levels per top-level row.
    // Total levels = 40 + 120 + 15 + 200 + 60 = 435, total top-level rows = 15.
    let specs: [(u32, u64, u32); 5] = [
        (40, 0, 3),  // rows 0..3
        (120, 3, 4), // rows 3..7
        (15, 7, 1),  // rows 7..8
        (200, 8, 4), // rows 8..12
        (60, 12, 3), // rows 12..15
    ];
    let total_levels: u64 = specs.iter().map(|&(n, _, _)| u64::from(n)).sum();

    for (is_v2, codec) in [
        (false, Compression::SNAPPY),
        (true, Compression::SNAPPY),
        (true, Compression::UNCOMPRESSED),
    ] {
        let codec_id = CompressionCodec::from(codec);
        let dict_raw = plain(&[10, 20, 30]);
        let dict_bytes = dict_page(&[10, 20, 30], codec, None);
        // Put an IndexPage before the dictionary inside `dict_prefix` to verify
        // prefix scanning uses full header parsing.
        let mut prefix = unknown_page(1, 5);
        prefix.extend_from_slice(&dict_bytes);

        let mut chunk_vec = prefix.clone();
        let mut page_slices = Vec::new();
        for (idx, &(num_values, _first_row, row_count)) in specs.iter().enumerate() {
            let raw: Vec<u8> = (0..num_values as usize)
                .map(|j| ((idx * 37 + j) & 0xff) as u8)
                .collect();
            let encoded = if is_v2 {
                v2_page_with_counts(
                    num_values,
                    idx as i32,
                    row_count,
                    &raw,
                    codec,
                    codec != Compression::UNCOMPRESSED,
                    None,
                )
            } else {
                v1_page_with_crc(num_values, &raw, codec, None)
            };
            let offset = chunk_start + chunk_vec.len() as u64;
            chunk_vec.extend_from_slice(&encoded);
            page_slices.push((offset, Bytes::from(encoded)));
        }

        // Contiguous reads the dictionary and all five data pages.
        let mut contig = Pages::new(
            Bytes::from(chunk_vec),
            chunk_start,
            total_levels,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        );
        let Some(Page::Dictionary(c_dict)) = contig.next().unwrap() else {
            panic!("expected dictionary page");
        };
        assert_eq!(
            contig.body(&c_dict.body).unwrap().as_slice(),
            dict_raw.as_slice()
        );
        let mut c_bodies = Vec::new();
        for (num_values, _, _) in specs {
            let Some(Page::Data(h)) = contig.next().unwrap() else {
                panic!("expected contiguous data page");
            };
            assert_eq!(h.rows, num_values as usize);
            assert!(h.location.is_none());
            c_bodies.push(contig.body(&h.body).unwrap().to_vec());
        }
        assert!(contig.next().unwrap().is_none());
        let c_metrics = contig.take_metrics();
        assert_eq!(c_metrics.pages_skipped, 0);
        assert_eq!(
            c_metrics.pages_decompressed,
            if codec == Compression::UNCOMPRESSED {
                0
            } else {
                6
            }
        );

        // Sparse receives the same dictionary prefix, but only pages 1 and 3.
        let selected = [1, 3];
        let sparse_pages = selected
            .into_iter()
            .map(|ord| {
                let (_, first_row, row_count) = specs[ord];
                let (offset, encoded) = &page_slices[ord];
                SparsePage {
                    page_ordinal: ord as u32,
                    file_offset: *offset,
                    first_row_index: first_row,
                    row_count: u64::from(row_count),
                    bytes: encoded.clone(),
                }
            })
            .collect();
        let mut sparse = Pages::new_sparse(
            Some((Bytes::from(prefix), chunk_start)),
            sparse_pages,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        );
        let Some(Page::Dictionary(s_dict)) = sparse.next().unwrap() else {
            panic!("expected dictionary page from Sparse");
        };
        assert_eq!(
            sparse.body(&s_dict.body).unwrap().as_slice(),
            dict_raw.as_slice()
        );
        for ord in selected {
            let Some(Page::Data(h)) = sparse.next().unwrap() else {
                panic!("expected sparse data page {ord}");
            };
            let (num_values, first_row, row_count) = specs[ord];
            assert_eq!(h.rows, num_values as usize);
            assert_eq!(
                h.location,
                Some(PageLocationMeta {
                    page_ordinal: ord as u32,
                    first_row_index: first_row,
                    row_count: u64::from(row_count),
                })
            );
            assert_eq!(sparse.body(&h.body).unwrap().as_slice(), c_bodies[ord]);
        }
        assert!(sparse.next().unwrap().is_none());
        let s_metrics = sparse.take_metrics();
        assert_eq!(s_metrics.pages_skipped, 0);
        assert_eq!(
            s_metrics.pages_decompressed,
            if codec == Compression::UNCOMPRESSED {
                0
            } else {
                3
            }
        );
    }
}

#[cfg(feature = "snap")]
#[test]
fn sparse_push_page_preserves_last_buffer_reuse_across_windows() {
    let codec = Compression::SNAPPY;
    let codec_id = CompressionCodec::SNAPPY;
    let big_raw = vec![0x5au8; 16 * 1024];
    let small1_raw = vec![0xa5u8; 2 * 1024];
    let small2_raw = vec![0x3cu8; 4 * 1024];

    let make_sp = |ord: u32, file_offset: u64, raw: &[u8]| SparsePage {
        page_ordinal: ord,
        file_offset,
        first_row_index: u64::from(ord) * 100,
        row_count: 100,
        bytes: Bytes::from(v1_page_with_crc(100, raw, codec, None)),
    };

    let mut sparse = Pages::new_sparse(
        None,
        VecDeque::from([make_sp(0, 1000, &big_raw)]),
        Decompressor::try_new(codec_id).unwrap(),
        1 << 20,
        true,
    );

    // Window 1: decompress 16 KiB page, then drop buffer so `PagePool` can recycle it.
    let Some(Page::Data(h0)) = sparse.next().unwrap() else {
        panic!("expected page 0");
    };
    let b0 = sparse.body(&h0.body).unwrap();
    assert_eq!(b0.as_slice(), big_raw.as_slice());
    let ptr_after_w1 = b0.as_ptr() as usize;
    drop(b0);
    assert!(sparse.next().unwrap().is_none());
    let cap_after_w1 = sparse.kept_capacity();
    assert!(cap_after_w1 >= big_raw.len());

    // Window 2: push_page + extend_pages on the same `Pages` instance reuses the allocation.
    sparse.push_page(make_sp(1, 5000, &small1_raw));
    sparse.extend_pages([make_sp(2, 9000, &small2_raw)]);

    let Some(Page::Data(h1)) = sparse.next().unwrap() else {
        panic!("expected page 1");
    };
    let b1 = sparse.body(&h1.body).unwrap();
    assert_eq!(b1.as_slice(), small1_raw.as_slice());
    assert_eq!(
        b1.as_ptr() as usize,
        ptr_after_w1,
        "must reuse buffer across windows"
    );
    drop(b1);

    let Some(Page::Data(h2)) = sparse.next().unwrap() else {
        panic!("expected page 2");
    };
    let b2 = sparse.body(&h2.body).unwrap();
    assert_eq!(b2.as_slice(), small2_raw.as_slice());
    assert_eq!(
        b2.as_ptr() as usize,
        ptr_after_w1,
        "must keep reusing buffer"
    );
    drop(b2);

    assert!(sparse.next().unwrap().is_none());
    assert_eq!(sparse.kept_capacity(), cap_after_w1);
    sparse.record_pages_skipped(2);
    let m = sparse.take_metrics();
    assert_eq!((m.pages_decompressed, m.pages_skipped), (3, 2));
    assert_eq!(sparse.take_metrics(), PageMetrics::default());
}

#[cfg(feature = "snap")]
#[test]
fn skipped_corrupt_crc_page_is_ignored_and_selected_reports_exact_file_offset() {
    let chunk_start = 4096u64;
    let codec = Compression::SNAPPY;
    let codec_id = CompressionCodec::SNAPPY;
    let p0 = v1_page_with_crc(10, &plain(&[1, 2, 3, 4]), codec, None);
    // Page 1 has an intentionally wrong CRC.
    let p1 = v1_page_with_crc(10, &plain(&[5, 6, 7, 8]), codec, Some(0xdead_beef));
    let p2 = v1_page_with_crc(10, &plain(&[9, 10, 11, 12]), codec, None);

    let p0_off = chunk_start;
    let p1_off = p0_off + p0.len() as u64;
    let p2_off = p1_off + p1.len() as u64;
    let sparse_page = |page_ordinal, file_offset, bytes| SparsePage {
        page_ordinal,
        file_offset,
        first_row_index: u64::from(page_ordinal) * 10,
        row_count: 10,
        bytes: Bytes::from(bytes),
    };

    // Supplying only pages 0 and 2 skips corrupt page 1 without error.
    let mut skipped = Pages::new_sparse(
        None,
        VecDeque::from([sparse_page(0, p0_off, p0), sparse_page(2, p2_off, p2)]),
        Decompressor::try_new(codec_id).unwrap(),
        1 << 20,
        true,
    );
    let mut decoded = Vec::new();
    while let Some(Page::Data(h)) = skipped.next().unwrap() {
        decoded.push(skipped.body(&h.body).unwrap().to_vec());
    }
    assert_eq!(decoded, [plain(&[1, 2, 3, 4]), plain(&[9, 10, 11, 12])]);
    assert_eq!(skipped.take_metrics().pages_decompressed, 2);

    // Supplying corrupt page 1 reports its exact file offset.
    let mut sparse_bad = Pages::new_sparse(
        None,
        VecDeque::from([sparse_page(1, p1_off, p1)]),
        Decompressor::try_new(codec_id).unwrap(),
        1 << 20,
        true,
    );
    let Some(Page::Data(h)) = sparse_bad.next().unwrap() else {
        panic!("expected sparse page 1");
    };
    let err = sparse_bad.body(&h.body).unwrap_err();
    assert!(
        matches!(err.kind(), par1_format::errors::ParquetErrorKind::ChecksumMismatch { offset, expected: 0xdead_beef, .. } if *offset == p1_off),
        "unexpected error: {err:?}"
    );

    assert_eq!(sparse_bad.take_metrics().pages_decompressed, 0);
}

#[cfg(feature = "snap")]
#[test]
fn sparse_rejects_duplicate_dictionary_pages_in_prefix() {
    let codec = Compression::SNAPPY;
    let dup_dict = [dict_page(&[1], codec, None), dict_page(&[2], codec, None)].concat();
    let mut dup = Pages::new_sparse(
        Some((Bytes::from(dup_dict), 64)),
        VecDeque::new(),
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        1 << 20,
        false,
    );
    assert!(matches!(dup.next().unwrap(), Some(Page::Dictionary(_))));
    assert!(dup.next().is_err(), "second dictionary page must error");
}

#[cfg(feature = "snap")]
#[test]
fn v2_num_nulls_and_uncompressed_v2_decompression_metrics() {
    let raw = plain(&[1, 2, 3, 4]);
    let p_zero = v2_page_with_counts(4, 0, 4, &raw, Compression::SNAPPY, true, None);
    let p_seven = v2_page_with_counts(10, 7, 10, &raw, Compression::SNAPPY, false, None);
    let p_neg = v2_page_with_counts(4, -1, 4, &raw, Compression::SNAPPY, true, None);
    let chunk_start = 128u64;
    let off0 = chunk_start;
    let off1 = off0 + p_zero.len() as u64;
    let off2 = off1 + p_seven.len() as u64;
    let chunk = Bytes::from([p_zero.as_slice(), p_seven.as_slice(), p_neg.as_slice()].concat());

    let check = |mut p: Pages| {
        let mut nulls = Vec::new();
        while let Some(Page::Data(h)) = p.next().unwrap() {
            let DataKind::V2 { num_nulls, .. } = h.kind else {
                panic!("expected V2");
            };
            nulls.push(num_nulls);
            assert_eq!(p.body(&h.body).unwrap().as_slice(), raw.as_slice());
        }
        assert_eq!(nulls, [Some(0), Some(7), None]);
        // Only p_zero and p_neg are compressed; p_seven has is_compressed=false.
        assert_eq!(p.take_metrics().pages_decompressed, 2);
    };

    check(Pages::new(
        chunk,
        chunk_start,
        18,
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        1 << 20,
        true,
    ));
    check(Pages::new_sparse(
        None,
        VecDeque::from([
            SparsePage {
                page_ordinal: 0,
                file_offset: off0,
                first_row_index: 0,
                row_count: 4,
                bytes: Bytes::from(p_zero),
            },
            SparsePage {
                page_ordinal: 1,
                file_offset: off1,
                first_row_index: 4,
                row_count: 10,
                bytes: Bytes::from(p_seven),
            },
            SparsePage {
                page_ordinal: 2,
                file_offset: off2,
                first_row_index: 14,
                row_count: 4,
                bytes: Bytes::from(p_neg),
            },
        ]),
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        1 << 20,
        true,
    ));

    // ARROW-10353 (`v2_always_compressed`) works identically on Sparse.
    let lying = v2_page(&[1, 2, 3, 4], Compression::SNAPPY, false);
    let mut sparse_v2 = Pages::new_sparse(
        None,
        VecDeque::from([SparsePage {
            page_ordinal: 0,
            file_offset: 256,
            first_row_index: 0,
            row_count: 4,
            bytes: Bytes::from(lying),
        }]),
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        1 << 20,
        false,
    )
    .with_v2_always_compressed(true);
    let Some(Page::Data(h)) = sparse_v2.next().unwrap() else {
        panic!("expected lying V2 page");
    };
    assert_eq!(sparse_v2.body(&h.body).unwrap().as_slice(), raw.as_slice());
    assert_eq!(sparse_v2.take_metrics().pages_decompressed, 1);
}

#[test]
fn decompressing_page_fills_recycles_and_verifies_crc() {
    let pool = PagePool::with_limits(4, 4 << 20);
    let values: Vec<i32> = (0..20_000i32)
        .map(|i| i.wrapping_mul(31) ^ 0x5A5A)
        .collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        let mut body = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(&raw, &mut body)
            .unwrap();
        let crc = crc32fast::hash(&body);

        let mut page_bytes = Vec::new();
        encode_data_page_v1_header(
            &mut page_bytes,
            &DataPageV1Header {
                uncompressed_size: raw.len(),
                compressed_size: body.len(),
                crc: Some(crc),
                num_values: values.len() as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        page_bytes.extend_from_slice(&body);

        // 1. Fresh allocation: incremental fill + early drop recycles buffer.
        let mut p = Pages::new(
            Bytes::from(page_bytes.clone()),
            0,
            values.len() as u64,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        )
        .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(h)) = p.next().unwrap() else {
            panic!("expected data page");
        };
        assert!(p.supports_streaming(&h.body));
        let mut page = p.begin_decompress(&h.body).unwrap().unwrap();
        let got = p.fill_decompressing_to(&mut page, 4096).unwrap();
        assert!(got >= 4096);
        assert_eq!(&page.avail()[..got], &raw[..got]);
        drop(page);
        assert_eq!(pool.len(), 1);
        assert_eq!(p.take_metrics().pages_decompressed, 1);

        // 2. Pooled buffer reuse: finish + seal into PageBuffer matches raw.
        let mut p2 = Pages::new(
            Bytes::from(page_bytes.clone()),
            0,
            values.len() as u64,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        )
        .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(h2)) = p2.next().unwrap() else {
            panic!("expected data page");
        };
        let mut page2 = p2.begin_decompress(&h2.body).unwrap().unwrap();
        p2.finish_decompressing(&mut page2).unwrap();
        let sealed = page2.into_page_buffer().unwrap();
        assert_eq!(sealed.as_slice(), raw.as_slice());
        drop(sealed);
        assert_eq!(pool.len(), 1);

        // 3. CRC mismatch rejected before allocating or filling.
        let mut bad_bytes = page_bytes;
        *bad_bytes.last_mut().unwrap() ^= 0x01;
        let mut p_bad = Pages::new(
            Bytes::from(bad_bytes),
            0,
            values.len() as u64,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        )
        .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(h_bad)) = p_bad.next().unwrap() else {
            panic!("expected data page");
        };
        assert!(matches!(
            (p_bad.begin_decompress(&h_bad.body))
                .as_ref()
                .map_err(|e| e.kind()),
            Err(par1_format::errors::ParquetErrorKind::ChecksumMismatch { .. })
        ));

        // 4. Once `fill_decompressing_to` fails (including on a fresh buffer where
        // LZ4_RAW/ZSTD partially write before failing), `avail()` stays
        // in-bounds and subsequent fill/seal calls fail cleanly.
        let mut rng_state = 0x9e37_79b9_7f4a_7c15u64;
        let mut fail_raw = Vec::with_capacity(300 << 10);
        while fail_raw.len() < 300 << 10 {
            fail_raw.extend_from_slice(b"page-stream-corruption-test-");
            for _ in 0..2 {
                rng_state = rng_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                fail_raw.extend_from_slice(&rng_state.to_le_bytes());
            }
        }
        fail_raw.truncate(300 << 10);
        let mut corrupt_body = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(&fail_raw, &mut corrupt_body)
            .unwrap();
        if codec_id == CompressionCodec::ZSTD {
            let at = corrupt_body.len() - 32;
            for b in &mut corrupt_body[at..at + 16] {
                *b ^= 0xFF;
            }
        } else {
            corrupt_body.truncate(corrupt_body.len() - 8);
        }
        let fail_num_values = (fail_raw.len() / 4) as u32;
        let mut bad_page = Vec::new();
        encode_data_page_v1_header(
            &mut bad_page,
            &DataPageV1Header {
                uncompressed_size: fail_raw.len(),
                compressed_size: corrupt_body.len(),
                crc: None,
                num_values: fail_num_values,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        bad_page.extend_from_slice(&corrupt_body);
        // Fresh pool so `!wholly_init` exercises `avail()` bounds on Err.
        let fresh_pool = PagePool::for_columns(1);
        let mut p_fail = Pages::new(
            Bytes::from(bad_page),
            0,
            u64::from(fail_num_values),
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            false,
        )
        .with_page_pool(fresh_pool);
        let Some(Page::Data(h_fail)) = p_fail.next().unwrap() else {
            panic!("expected data page");
        };
        let mut page_fail = p_fail.begin_decompress(&h_fail.body).unwrap().unwrap();
        let before = p_fail.fill_decompressing_to(&mut page_fail, 4096).unwrap();
        assert!(before >= 4096 && before < fail_raw.len());
        assert!(p_fail.finish_decompressing(&mut page_fail).is_err());
        assert!(page_fail.is_failed());
        assert_eq!(page_fail.avail_len(), before);
        assert_eq!(page_fail.avail(), &fail_raw[..before]);
        assert!(p_fail.fill_decompressing_to(&mut page_fail, 4096).is_err());
        assert!(page_fail.into_page_buffer().is_err());
    }
}

#[test]
fn pinned_slice_drops_dependent_before_owner_on_normal_and_error_paths() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropOrder {
        events: Arc<Mutex<Vec<&'static str>>>,
        label: &'static str,
    }

    impl Drop for DropOrder {
        fn drop(&mut self) {
            self.events.lock().unwrap().push(self.label);
        }
    }

    struct TrackedOwner {
        bytes: Bytes,
        _drop: DropOrder,
    }

    // SAFETY: delegates to owned `Bytes` with a fixed heap address.
    unsafe impl StableSlice for TrackedOwner {
        fn as_stable_slice(&self) -> &[u8] {
            self.bytes.as_ref()
        }
    }

    struct Dependent {
        slice: &'static [u8],
        _drop: DropOrder,
    }

    let seq = Arc::new(AtomicUsize::new(0));

    // 1. Normal drop: dependent drops before owner.
    let events = Arc::new(Mutex::new(Vec::new()));
    let owner = TrackedOwner {
        bytes: Bytes::from(vec![1u8, 2, 3, 4]),
        _drop: DropOrder {
            events: Arc::clone(&events),
            label: "owner",
        },
    };
    // SAFETY: `Dependent` does not leak `s` outside itself.
    let pinned = unsafe {
        PinnedSlice::try_new(owner, |s| {
            seq.fetch_add(1, Ordering::Relaxed);
            Ok::<_, ()>(Dependent {
                slice: s,
                _drop: DropOrder {
                    events: Arc::clone(&events),
                    label: "dep",
                },
            })
        })
        .unwrap()
    };
    assert_eq!(pinned.get().slice, &[1, 2, 3, 4]);
    drop(pinned);
    assert_eq!(*events.lock().unwrap(), vec!["dep", "owner"]);

    // 2. `try_map` error path: old dependent drops before owner.
    let events = Arc::new(Mutex::new(Vec::new()));
    let owner = TrackedOwner {
        bytes: Bytes::from(vec![5u8, 6, 7, 8]),
        _drop: DropOrder {
            events: Arc::clone(&events),
            label: "owner",
        },
    };
    // SAFETY: `Dependent` does not leak `s` outside itself.
    let pinned = unsafe {
        PinnedSlice::try_new(owner, |s| {
            Ok::<_, ()>(Dependent {
                slice: s,
                _drop: DropOrder {
                    events: Arc::clone(&events),
                    label: "dep1",
                },
            })
        })
        .unwrap()
    };
    // SAFETY: closure does not leak `s` or `dep.slice`.
    let err: std::result::Result<PinnedSlice<Dependent, TrackedOwner>, &'static str> = unsafe {
        pinned.try_map(|dep, s| {
            assert_eq!(dep.slice, s);
            Err("boom")
        })
    };
    assert!(err.is_err());
    assert_eq!(*events.lock().unwrap(), vec!["dep1", "owner"]);
}

#[test]
fn aligned_buf_alignment_zero_cap_and_init_hwm() {
    // Zero-capacity allocation must never touch the allocator and drops cleanly.
    let empty = AlignedBuf::empty();
    assert_eq!(empty.capacity(), 0);
    assert_eq!(empty.init_len(), 0);
    assert_eq!(empty.as_init_slice(0), &[]);
    let empty2 = AlignedBuf::try_with_capacity(0).unwrap();
    assert_eq!(empty2.capacity(), 0);
    drop(empty);
    drop(empty2);

    // Non-zero capacities round up to 64B multiples and satisfy 64B alignment.
    for req in [1usize, 7, 63, 64, 65, 4096, 65_537, 131_072] {
        let mut buf = AlignedBuf::try_with_capacity(req).unwrap();
        assert!(buf.capacity() >= req);
        assert_eq!(buf.capacity() % 64, 0);
        assert_eq!((buf.as_ptr() as usize) % 64, 0);
        assert_eq!(buf.init_len(), 0);

        let prefix = b"hello-aligned";
        if buf.capacity() >= prefix.len() {
            buf.write_prefix(prefix);
            assert_eq!(buf.init_len(), prefix.len());
            assert_eq!(buf.as_init_slice(prefix.len()), prefix);
        }
        buf.zero_fill_to(req);
        assert!(buf.init_len() >= req);
        if req > prefix.len() {
            assert_eq!(&buf.as_init_slice(req)[..prefix.len()], prefix);
            assert!(
                buf.as_init_slice(req)[prefix.len()..]
                    .iter()
                    .all(|&b| b == 0)
            );
        }
        drop(buf);
    }
}

#[test]
fn size_classed_page_pool_lifo_eviction_local_cache_and_concurrency() {
    let pool = PagePool::with_limits(8, 1 << 20);

    // Size-class placement + LIFO locality + fit bounds.
    let mut b_small = AlignedBuf::try_with_capacity(16 << 10).unwrap();
    b_small.zero_fill_to(16 << 10);
    let ptr_small = b_small.as_ptr() as usize;

    let mut b_med_1 = AlignedBuf::try_with_capacity(128 << 10).unwrap();
    b_med_1.zero_fill_to(128 << 10);
    let mut b_med_2 = AlignedBuf::try_with_capacity(128 << 10).unwrap();
    b_med_2.zero_fill_to(128 << 10);
    let ptr_med_2 = b_med_2.as_ptr() as usize;

    pool.release_aligned(b_small);
    pool.release_aligned(b_med_1);
    pool.release_aligned(b_med_2);
    assert_eq!(pool.len(), 3);

    // LIFO within the 128 KiB bucket returns `b_med_2` first.
    let got = pool.acquire_aligned(120 << 10).unwrap();
    assert_eq!(got.as_ptr() as usize, ptr_med_2);
    assert_eq!(got.init_len(), 128 << 10);
    assert_eq!((got.as_ptr() as usize) % 64, 0);

    // Tiny request must not grab the remaining 128 KiB buffer (> 16 + 64 KiB),
    // but does grab the 16 KiB buffer.
    let got_small = pool.acquire_aligned(16).unwrap();
    assert_eq!(got_small.as_ptr() as usize, ptr_small);

    // LocalPageCache parks up to 2 buffers locally and overflows older to pool.
    let mut local = LocalPageCache::default();
    local.release(got, &pool);
    local.release(got_small, &pool);
    assert_eq!(pool.len(), 1); // only `b_med_1` in shared pool
    let reused_local = local
        .acquire_within(100 << 10, PagePool::max_fit_capacity(100 << 10))
        .unwrap();
    assert_eq!(reused_local.as_ptr() as usize, ptr_med_2);
    local.release(reused_local, &pool);
    local.drain_into(&pool);
    assert_eq!(pool.len(), 3);

    // Eviction enforces `max_buffers` and `max_bytes`.
    for _ in 0..16 {
        let buf = AlignedBuf::try_with_capacity(96 << 10).unwrap();
        pool.release_aligned(buf);
    }
    assert!(pool.len() <= 8);
    assert!(pool.total_bytes() <= (1 << 20));

    // Concurrent multi-threaded acquire/release across multiple size classes.
    let shared = PagePool::for_columns(8);
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let p = Arc::clone(&shared);
        handles.push(std::thread::spawn(move || {
            let sizes = [4 << 10, 32 << 10, 96 << 10, 256 << 10];
            for iter in 0..40usize {
                let sz = sizes[(tid + iter) % sizes.len()];
                let mut buf = p
                    .acquire_aligned(sz)
                    .unwrap_or_else(|| AlignedBuf::try_with_capacity(sz).unwrap());
                assert!(buf.capacity() >= sz);
                assert_eq!((buf.as_ptr() as usize) % 64, 0);
                buf.write_prefix(&(tid as u32).to_le_bytes());
                let page = PageBuffer::from_pooled_aligned(buf, 4, &p);
                assert_eq!(page.as_slice(), &(tid as u32).to_le_bytes());
                assert_eq!((page.as_ptr() as usize) % 64, 0);
                drop(page);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert!(shared.len() > 0);
}

#[test]
fn alloc_capacity_reuses_buffer_across_creeping_page_sizes() {
    // Every `alloc_capacity(len)` must fit inside `max_fit_capacity(len)` so a
    // freshly allocated buffer is always accepted back by `acquire_aligned` for
    // the same page size, while giving headroom for creeping page sizes.
    for len in [
        0usize,
        1,
        64,
        4095,
        4096,
        16 << 10,
        64 << 10,
        128 << 10,
        300 << 10,
        1 << 20,
        1_050_000,
        1_100_000,
        1_160_000,
        4 << 20,
    ] {
        let cap = PagePool::alloc_capacity(len);
        assert!(cap >= len, "len={len} cap={cap}");
        if len > 0 {
            let max_fit = PagePool::max_fit_capacity(len);
            assert!(cap <= max_fit, "len={len} cap={cap} max_fit={max_fit}");
        }
        if len >= (4 << 10) {
            assert_eq!(cap % 64, 0, "len={len} cap={cap}");
        }
    }

    // Creeping page sizes `1.00 -> 1.05 -> 1.10 -> 1.12 MiB` must reuse the
    // exact same underlying buffer allocation without triggering fresh
    // allocations or OS page faults.
    let mut p = Pages::new(Bytes::new(), 0, 0, None, 16 << 20, false);
    let first = p.acquire_aligned(1 << 20).unwrap();
    let first_ptr = first.as_ptr();
    assert_eq!(first.capacity(), (1 << 20) + (128 << 10));
    p.release_aligned_local(first);

    for sz in [1_050_000usize, 1_100_000, 1_160_000] {
        let reused = p.acquire_aligned(sz).unwrap();
        assert_eq!(
            reused.as_ptr(),
            first_ptr,
            "creeping size {sz} must reuse warm aligned buffer"
        );
        p.release_aligned_local(reused);
    }

    // Downward-fluctuating page sizes `1.14 -> 1.03 -> 1.08 -> 1.12 MiB` must
    // also stay within the symmetric `[-10%, +12.5%]` reuse window without
    // evicting the warm allocation.
    let mut p2 = Pages::new(Bytes::new(), 0, 0, None, 16 << 20, false);
    let first2 = p2.acquire_aligned(1_195_376).unwrap();
    let first2_ptr = first2.as_ptr();
    p2.release_aligned_local(first2);

    for sz in [1_080_033usize, 1_132_462, 1_174_405] {
        let reused = p2.acquire_aligned(sz).unwrap();
        assert_eq!(
            reused.as_ptr(),
            first2_ptr,
            "fluctuating size {sz} must reuse warm aligned buffer"
        );
        p2.release_aligned_local(reused);
    }

    // Pages up to 127 KiB must not round over glibc's 128 KiB M_MMAP_THRESHOLD
    // once 64-byte posix_memalign alignment/header padding (~112 B) is added.
    const HEAP_CAP: usize = (128 << 10) - 1024;
    for len in [115 << 10, 120 << 10, 126 << 10, HEAP_CAP] {
        let cap = PagePool::alloc_capacity(len);
        assert!(cap >= len && cap <= HEAP_CAP, "len={len} cap={cap}");
        assert_eq!(cap % 64, 0, "len={len} cap={cap}");
    }
    assert_eq!(PagePool::alloc_capacity(128 << 10), 144 << 10);
}

#[test]
fn pages_try_new_rejects_unsupported_codec_eagerly() {
    assert!(matches!(
        (Pages::try_new(Bytes::new(), 0, 0, CompressionCodec::LZO, 1 << 20, false))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::NYI(_))
    ));
    assert!(matches!(
        (Pages::try_new_sparse(None, VecDeque::new(), CompressionCodec::LZO, 1 << 20, false))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::NYI(_))
    ));
}

#[test]
fn page_pool_recycles_decompressors_across_errors_and_threads() {
    for codec in [
        Compression::ZSTD(Default::default()),
        Compression::GZIP(Default::default()),
    ] {
        let id = CompressionCodec::from(codec);
        if Decompressor::check_codec(id).is_err() {
            continue;
        }
        let pool = PagePool::for_columns(4);
        assert_eq!(pool.pooled_decompressors(id), 0);

        let payload: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
        let good_body = compressed(codec, &payload);
        let good_chunk = v1_page(1, &good_body, payload.len());
        let bad_chunk = v1_page(1, &[0xFF, 0xFE, 0xFD, 0xFC], 128);

        // Two sequential Pages readers share one pooled decompressor.
        for _ in 0..2 {
            let mut p = Pages::try_new(Bytes::from(good_chunk.clone()), 4, 1, id, 1 << 20, false)
                .unwrap()
                .with_page_pool(Arc::clone(&pool));
            let Some(Page::Data(header)) = p.next().unwrap() else {
                panic!("expected data page");
            };
            assert_eq!(p.body(&header.body).unwrap().as_slice(), payload.as_slice());
            assert_eq!(pool.pooled_decompressors(id), 1);
        }

        // Decompression failure still returns the checked-out decompressor and
        // subsequent valid pages decode cleanly with the recycled context.
        let mut bad = Pages::try_new(Bytes::from(bad_chunk), 4, 1, id, 1 << 20, false)
            .unwrap()
            .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(bad_header)) = bad.next().unwrap() else {
            panic!("expected data page");
        };
        assert!(bad.body(&bad_header.body).is_err());
        assert_eq!(pool.pooled_decompressors(id), 1);

        let mut after_err =
            Pages::try_new(Bytes::from(good_chunk.clone()), 4, 1, id, 1 << 20, false)
                .unwrap()
                .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(header)) = after_err.next().unwrap() else {
            panic!("expected data page");
        };
        assert_eq!(
            after_err.body(&header.body).unwrap().as_slice(),
            payload.as_slice()
        );
        assert_eq!(pool.pooled_decompressors(id), 1);

        // Concurrent threads safely share the pool and stay within cap.
        let threads: Vec<_> = (0..20)
            .map(|_| {
                let pool = Arc::clone(&pool);
                let chunk = good_chunk.clone();
                let expected = payload.clone();
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        let mut p =
                            Pages::try_new(Bytes::from(chunk.clone()), 4, 1, id, 1 << 20, false)
                                .unwrap()
                                .with_page_pool(Arc::clone(&pool));
                        let Some(Page::Data(h)) = p.next().unwrap() else {
                            panic!("expected data page");
                        };
                        assert_eq!(p.body(&h.body).unwrap().as_slice(), expected.as_slice());
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let cached = pool.pooled_decompressors(id);
        assert!((1..=16).contains(&cached), "cached={cached}");
    }
}

#[test]
fn decompressing_page_returns_zstd_decompressor_on_drop_and_seal() {
    let id = CompressionCodec::ZSTD;
    if Decompressor::check_codec(id).is_err() {
        return;
    }
    let pool = PagePool::for_columns(2);
    let payload: Vec<u8> = (0..8192).map(|i| (i % 199) as u8).collect();
    let body = compressed(Compression::ZSTD(Default::default()), &payload);
    let chunk = v1_page(1, &body, payload.len());

    // Early drop returns the checked-out decompressor.
    {
        let mut p = Pages::try_new(Bytes::from(chunk.clone()), 4, 1, id, 1 << 20, false)
            .unwrap()
            .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(h)) = p.next().unwrap() else {
            panic!("expected data page");
        };
        let mut dp = p.begin_decompress(&h.body).unwrap().unwrap();
        assert_eq!(pool.pooled_decompressors(id), 0);
        p.fill_decompressing_to(&mut dp, 1024).unwrap();
        assert!(dp.avail_len() >= 1024);
        drop(dp);
        assert_eq!(pool.pooled_decompressors(id), 1);
    }

    // Full fill + seal via into_page_buffer also returns the decompressor.
    {
        let mut p = Pages::try_new(Bytes::from(chunk), 4, 1, id, 1 << 20, false)
            .unwrap()
            .with_page_pool(Arc::clone(&pool));
        let Some(Page::Data(h)) = p.next().unwrap() else {
            panic!("expected data page");
        };
        let mut dp = p.begin_decompress(&h.body).unwrap().unwrap();
        assert_eq!(pool.pooled_decompressors(id), 0);
        p.finish_decompressing(&mut dp).unwrap();
        let buf = dp.into_page_buffer().unwrap();
        assert_eq!(pool.pooled_decompressors(id), 1);
        assert_eq!(buf.as_slice(), payload.as_slice());
    }
}
