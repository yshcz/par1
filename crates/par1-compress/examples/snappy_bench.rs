//! Times Snappy decompression of the pages of a Parquet file, `snap`
//! against the variants of this crate's decoder, page by page into a
//! reused destination (the decode loop alone) and into a fresh one per page
//! (allocation, first-touch faults and, for `snap`, the zero-fill).
//!
//! ```text
//! cargo run --release -p par1-compress --features snap,test-utils \
//!     --example snappy_bench -- [path/to/hits_1.parquet]
//! ```
//!
//! The file defaults to `PAR1_CLICKBENCH_FILE`, else
//! `$PAR1_BENCH_DATA_DIR/clickbench/hits_1.parquet`, else
//! `~/.cache/par1/bench-data/clickbench/hits_1.parquet`. Every Snappy page
//! body is read once into memory and grouped as dictionary pages, data
//! pages of `BYTE_ARRAY` columns, and data pages of other columns.
//!
//! * `PAR1_SNAPPY_REPS` (default 7): passes per decoder; the best is kept.
//! * `PAR1_SNAPPY_ONLY`: run only the decoder of that name (for
//!   `perf stat`), with `PAR1_SNAPPY_REPS` passes.

use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use par1_compress::snappy_variants;
use par1_format::metadata::{MetadataOptions, decode_footer};
use par1_format::page_header::{PageHeaderOptions, PageKind, decode_page_header};
use par1_format::types::{CompressionCodec, Type as PhysicalType};

struct Page {
    body: Vec<u8>,
    len: usize,
}

#[derive(Default)]
struct Group {
    name: &'static str,
    pages: Vec<Page>,
}

impl Group {
    fn bytes(&self) -> usize {
        self.pages.iter().map(|p| p.len).sum()
    }
}

type Native = fn(&[u8], &mut [MaybeUninit<u8>]) -> Result<(), String>;

const NATIVE: [(&str, Native); 4] = [
    ("native-1", snappy_variants::decompress::<1, false>),
    ("native-2", snappy_variants::decompress::<2, false>),
    ("native-1-defer", snappy_variants::decompress::<1, true>),
    ("native-2-defer", snappy_variants::decompress::<2, true>),
];

fn path() -> PathBuf {
    if let Some(arg) = std::env::args_os().nth(1) {
        return arg.into();
    }
    if let Some(file) = std::env::var_os("PAR1_CLICKBENCH_FILE").filter(|v| !v.is_empty()) {
        return file.into();
    }
    let root = std::env::var_os("PAR1_BENCH_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let cache = std::env::var_os("XDG_CACHE_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache")
                });
            cache.join("par1/bench-data")
        });
    root.join("clickbench/hits_1.parquet")
}

fn read_groups(file: &[u8]) -> Vec<Group> {
    let meta = decode_footer(
        file,
        &MetadataOptions::new()
            .with_skip_statistics(true)
            .with_skip_size_statistics(true),
    )
    .expect("footer");
    let schema = &meta.file_metadata.schema_descr;
    let mut groups = vec![
        Group {
            name: "dictionary pages",
            ..Group::default()
        },
        Group {
            name: "BYTE_ARRAY data pages",
            ..Group::default()
        },
        Group {
            name: "other data pages",
            ..Group::default()
        },
    ];

    for rg in meta.row_groups.iter() {
        for (i, chunk) in rg.columns.iter().enumerate() {
            if chunk.compression != CompressionCodec::SNAPPY {
                continue;
            }
            let strings = schema.column(i).physical_type() == PhysicalType::BYTE_ARRAY;
            let mut pos = chunk.start_offset() as usize;
            let end = pos + chunk.total_compressed_size as usize;
            while pos < end {
                let (header, header_len) =
                    decode_page_header(&file[pos..end], &PageHeaderOptions::new()).expect("header");
                let body = &file[pos + header_len..pos + header_len + header.compressed_size];
                pos += header_len + header.compressed_size;
                let (group, levels) = match header.kind {
                    PageKind::DictionaryPage(_) => (0, 0),
                    PageKind::DataPage(_) => (if strings { 1 } else { 2 }, 0),
                    PageKind::DataPageV2(h) if h.is_compressed => (
                        if strings { 1 } else { 2 },
                        (h.def_levels_byte_len + h.rep_levels_byte_len) as usize,
                    ),
                    _ => continue,
                };
                if body.len() > levels && header.uncompressed_size > levels {
                    groups[group].pages.push(Page {
                        body: body[levels..].to_vec(),
                        len: header.uncompressed_size - levels,
                    });
                }
            }
        }
    }

    groups
}

/// The best of `reps` passes of `pass` over every page.
fn best(reps: usize, mut pass: impl FnMut()) -> Duration {
    (0..reps)
        .map(|_| {
            let start = Instant::now();
            pass();
            start.elapsed()
        })
        .min()
        .unwrap()
}

fn main() {
    let path = path();
    let file = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let groups = read_groups(&file);
    let reps: usize = std::env::var("PAR1_SNAPPY_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7)
        .max(1);
    let only = std::env::var("PAR1_SNAPPY_ONLY").ok();
    let run = |name: &str| only.as_deref().is_none_or(|o| o == name);

    let max = groups
        .iter()
        .flat_map(|g| &g.pages)
        .map(|p| p.len)
        .max()
        .unwrap_or(0);
    let mut reused = vec![0u8; max];
    let mut expected = vec![0u8; max];

    // Every variant decodes every page as `snap` does.
    if only.is_none() {
        let mut decoder = snap::raw::Decoder::new();
        for page in groups.iter().flat_map(|g| &g.pages) {
            let want = &mut expected[..page.len];
            decoder.decompress(&page.body, want).expect("snap");
            for (name, native) in NATIVE {
                let mut out = vec![MaybeUninit::uninit(); page.len];
                native(&page.body, &mut out).unwrap_or_else(|e| panic!("{name}: {e}"));
                // SAFETY: a successful decode initializes every byte.
                let got: Vec<u8> = out.iter().map(|b| unsafe { b.assume_init() }).collect();
                assert!(got == *want, "{name} differs from snap");
            }
        }
    }

    println!("{}", path.display());
    for group in &groups {
        let bytes = group.bytes();
        println!(
            "\n{}: {} pages, {:.1} MiB out, {:.1} MiB in",
            group.name,
            group.pages.len(),
            bytes as f64 / (1 << 20) as f64,
            group.pages.iter().map(|p| p.body.len()).sum::<usize>() as f64 / (1 << 20) as f64,
        );
        if group.pages.is_empty() {
            println!("  (no pages)");
            continue;
        }

        let mut results: Vec<(&str, Duration)> = Vec::new();
        let mut decoder = snap::raw::Decoder::new();
        if run("snap") {
            results.push((
                "snap",
                best(reps, || {
                    for page in &group.pages {
                        decoder
                            .decompress(&page.body, &mut reused[..page.len])
                            .unwrap();
                        std::hint::black_box(&reused[..page.len]);
                    }
                }),
            ));
        }
        if run("snap-fresh") {
            results.push((
                "snap-fresh",
                best(reps, || {
                    for page in &group.pages {
                        let mut out = vec![0u8; page.len];
                        decoder.decompress(&page.body, &mut out).unwrap();
                        std::hint::black_box(&out);
                    }
                }),
            ));
        }
        for (name, native) in NATIVE {
            if !run(name) {
                continue;
            }
            results.push((
                name,
                best(reps, || {
                    for page in &group.pages {
                        let out = &mut reused[..page.len];
                        // SAFETY: `MaybeUninit<u8>` has the layout of `u8`,
                        // and the decoder writes only initialized bytes
                        // into initialized memory.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                out.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                                out.len(),
                            )
                        };
                        native(&page.body, out).unwrap();
                        std::hint::black_box(&reused[..page.len]);
                    }
                }),
            ));
        }
        if run("native-2-fresh") {
            results.push((
                "native-2-fresh",
                best(reps, || {
                    for page in &group.pages {
                        let mut out = Vec::<u8>::with_capacity(page.len);
                        snappy_variants::decompress::<2, false>(
                            &page.body,
                            &mut out.spare_capacity_mut()[..page.len],
                        )
                        .unwrap();
                        // SAFETY: the decode initialized `page.len` bytes.
                        unsafe { out.set_len(page.len) };
                        std::hint::black_box(&out);
                    }
                }),
            ));
        }

        let base = results.iter().find(|(n, _)| *n == "snap").map(|(_, t)| *t);
        for (name, time) in &results {
            let gbps = bytes as f64 / time.as_secs_f64() / 1e9;
            let ratio = base.map_or(String::new(), |b| {
                format!("  {:.2}x vs snap", b.as_secs_f64() / time.as_secs_f64())
            });
            println!(
                "  {name:<16} {:>9.3} ms  {gbps:>6.2} GB/s{ratio}",
                time.as_secs_f64() * 1e3
            );
        }
    }
}
