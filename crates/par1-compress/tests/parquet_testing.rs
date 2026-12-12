//! Every page of the files of the apache `parquet-testing` repository,
//! walked with `par1_format`'s footer and page header readers and
//! decompressed with `Decompressor`, against the pages `parquet` reads.
//!
//! Runs only with `PARQUET_TEST_DATA` set to its `data` directory; the
//! files are not part of this repository.

use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::metadata::{MetadataOptions, decode_footer};
use par1_format::page_header::{PageHeaderOptions, PageKind, decode_page_header};
use par1_format::types::CompressionCodec;
use parquet::file::reader::{FileReader, SerializedFileReader};

/// The `LZ4` and `LZ4_RAW` files, which must be there and match.
const LZ4_FILES: [&str; 5] = [
    "hadoop_lz4_compressed.parquet",
    "hadoop_lz4_compressed_larger.parquet",
    "non_hadoop_lz4_compressed.parquet",
    "lz4_raw_compressed.parquet",
    "lz4_raw_compressed_larger.parquet",
];

/// The pages of each column chunk of a file, in file order.
type Chunks = Vec<Vec<Vec<u8>>>;

/// The pages of a file as `parquet` decompresses them, or `None` if it
/// cannot read them.
fn parquet_pages(file: &Bytes) -> Option<Chunks> {
    let reader = SerializedFileReader::new(file.clone()).ok()?;
    let mut chunks = Vec::new();
    for rg in 0..reader.num_row_groups() {
        let row_group = reader.get_row_group(rg).ok()?;
        for column in 0..row_group.num_columns() {
            let mut pages = Vec::new();
            for page in row_group.get_column_page_reader(column).ok()? {
                pages.push(page.ok()?.buffer().to_vec());
            }

            chunks.push(pages);
        }
    }

    Some(chunks)
}

/// The pages of a file as `par1` decompresses them, and the codecs it met;
/// index and unknown pages are skipped as `parquet` skips them.
fn par1_pages(file: &[u8]) -> Result<(Chunks, Vec<CompressionCodec>), String> {
    let metadata = decode_footer(file, &MetadataOptions::new()).map_err(|e| e.to_string())?;
    let mut chunks = Vec::new();
    let mut codecs = Vec::new();
    for rg in 0..metadata.num_row_groups() {
        let row_group = metadata.row_group(rg);
        for column in 0..row_group.num_columns() {
            let chunk = row_group.column(column);
            let compression = chunk.compression();
            if !codecs.contains(&compression) {
                codecs.push(compression);
            }

            let mut decompressor =
                Decompressor::try_new(compression).map_err(|e| format!("{compression}: {e}"))?;
            let start = chunk.start_offset() as usize;
            let end = start + chunk.total_compressed_size() as usize;
            let mut rest = file.get(start..end).ok_or("chunk out of the file")?;
            let mut pages = Vec::new();
            while !rest.is_empty() {
                let (header, header_len) = decode_page_header(rest, &PageHeaderOptions::new())
                    .map_err(|e| e.to_string())?;
                let body = rest
                    .get(header_len..header_len + header.compressed_size)
                    .ok_or("page body out of the chunk")?;
                rest = &rest[header_len + header.compressed_size..];

                let (levels, compressed) = match header.kind {
                    PageKind::DataPage(_) | PageKind::DictionaryPage(_) => (0, true),
                    PageKind::DataPageV2(h) => {
                        let levels = (h.rep_levels_byte_len + h.def_levels_byte_len) as usize;
                        (levels, h.is_compressed)
                    }
                    PageKind::IndexPage | PageKind::Unknown(_) => continue,
                };

                let (level_bytes, values_bytes) = body.split_at(levels);
                let mut page = level_bytes.to_vec();
                match decompressor.as_mut() {
                    Some(d) if compressed => d
                        .decompress(values_bytes, header.uncompressed_size - levels, &mut page)
                        .map_err(|e| format!("row group {rg} column {column}: {e}"))?,
                    _ => page.extend_from_slice(values_bytes),
                }

                pages.push(page);
            }

            chunks.push(pages);
        }
    }

    Ok((chunks, codecs))
}

#[test]
fn parquet_testing_files() {
    let Some(dir) = std::env::var_os("PARQUET_TEST_DATA") else {
        return;
    };

    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "parquet"))
        .collect();
    paths.sort();
    for name in LZ4_FILES {
        assert!(paths.iter().any(|p| p.ends_with(name)), "{name} is missing");
    }

    let mut failures = Vec::new();
    let mut skipped = Vec::new();
    let mut matched = 0;
    for path in &paths {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let file = Bytes::from(std::fs::read(path).unwrap());
        let Some(expected) = parquet_pages(&file) else {
            skipped.push(name);
            continue;
        };

        match par1_pages(&file) {
            Ok((pages, codecs)) if pages == expected => {
                matched += 1;
                let count: usize = pages.iter().map(Vec::len).sum();
                eprintln!("{name}: {count} pages of {codecs:?} match");
            }
            Ok(_) => failures.push(format!("{name}: pages differ")),
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }

    eprintln!("{matched} files match; parquet cannot read {skipped:?}");
    for name in LZ4_FILES {
        assert!(
            !skipped.iter().any(|s| s == name),
            "parquet cannot read {name}"
        );
    }

    assert!(failures.is_empty(), "{failures:#?}");
}
