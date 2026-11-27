//! Every input buffer (values, offsets, views, view data buffers, validity)
//! placed so that its last byte is the last byte before an inaccessible
//! page, or its first byte the first after one, so that any read past either
//! end faults at once, byte-exactly (libgmalloc only places allocations on 8-
//! or 16-byte boundaries). `PAR1_SEED` (default 0) and `PAR1_CASES`
//! set the seeds; each case prints its seed first.

use std::panic::RefUnwindSafe;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::helpers::flba::F16;
use crate::helpers::pick;
use arrow::array::*;
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn getpagesize() -> i32;
}

const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: i32 = 0x20;
const MAP_PRIVATE: i32 = 0x02;

struct Mapping {
    base: *mut u8,
    len: usize,
}

// SAFETY: the mapping is owned and only freed on drop
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}
impl RefUnwindSafe for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: `base..base + len` is the mapping made in `guarded`
        unsafe { munmap(self.base, self.len) };
    }
}

/// A buffer holding `bytes` with an inaccessible page right after its last
/// byte (`at_end`) or right before its first.
fn guarded(bytes: &[u8], at_end: bool) -> Buffer {
    // SAFETY: plain libc calls on a fresh anonymous mapping
    unsafe {
        let page = getpagesize() as usize;
        let data_pages = bytes.len().div_ceil(page).max(1);
        let len = (data_pages + 2) * page;
        let base = mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        );

        assert!(!base.is_null() && base as isize != -1, "mmap failed");

        // [guard][data pages][guard]
        assert_eq!(mprotect(base, page, PROT_NONE), 0);
        assert_eq!(mprotect(base.add(len - page), page, PROT_NONE), 0);
        let start = if at_end {
            base.add(len - page - bytes.len())
        } else {
            base.add(page)
        };

        std::ptr::copy_nonoverlapping(bytes.as_ptr(), start, bytes.len());
        let owner: Arc<Mapping> = Arc::new(Mapping { base, len });

        // A zero-length buffer still needs a non-null pointer
        Buffer::from_custom_allocation(NonNull::new(start).unwrap(), bytes.len(), owner)
    }
}

const LENS: &[usize] = &[
    0, 1, 2, 3, 4, 7, 8, 9, 12, 13, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
    256, 257,
];

fn validity(rng: &mut StdRng, n: usize, at_end: bool) -> Option<NullBuffer> {
    if rng.random_bool(0.3) {
        return None;
    }

    let p = pick(rng, &[0.0, 0.03, 0.5, 0.97, 1.0]);
    let offset = pick(rng, &[0usize, 1, 7, 8, 63]);
    let total = offset + n;
    let mut bytes = vec![0u8; total.div_ceil(8)];
    for i in 0..total {
        if !rng.random_bool(p) {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }

    let buf = guarded(&bytes, at_end);

    Some(NullBuffer::new(BooleanBuffer::new(buf, offset, n)))
}

fn byte_values(rng: &mut StdRng, n: usize) -> Vec<Vec<u8>> {
    let fixed = rng.random_bool(0.4).then(|| pick(rng, LENS));
    let distinct = pick(rng, &[1usize, 3, 50, usize::MAX]);
    let pool: Vec<Vec<u8>> = (0..distinct.min(n.max(1)))
        .map(|_| {
            let l = fixed.unwrap_or_else(|| pick(rng, LENS));
            (0..l)
                .map(|_| pick(rng, &[0u8, 0xFF, b'a', b'b']))
                .collect()
        })
        .collect();

    (0..n)
        .map(|_| pool[rng.random_range(0..pool.len())].clone())
        .collect()
}

fn byte_column(rng: &mut StdRng, dt: &DataType, n: usize, at_end: bool) -> ArrayRef {
    let vals = byte_values(rng, n);
    let nulls = validity(rng, n, at_end);

    match dt {
        DataType::Binary | DataType::LargeBinary => {
            let mut data = vec![];
            let mut offs = vec![0usize];
            for v in &vals {
                data.extend_from_slice(v);
                offs.push(data.len());
            }

            let data = guarded(&data, at_end);

            if *dt == DataType::Binary {
                let o: Vec<u8> = offs
                    .iter()
                    .flat_map(|&x| (x as i32).to_le_bytes())
                    .collect();
                let o = OffsetBuffer::new(ScalarBuffer::<i32>::from(guarded(&o, at_end)));
                Arc::new(BinaryArray::try_new(o, data, nulls).unwrap())
            } else {
                let o: Vec<u8> = offs
                    .iter()
                    .flat_map(|&x| (x as i64).to_le_bytes())
                    .collect();

                let o = OffsetBuffer::new(ScalarBuffer::<i64>::from(guarded(&o, at_end)));
                Arc::new(LargeBinaryArray::try_new(o, data, nulls).unwrap())
            }
        }
        _ => {
            // One data buffer per long value sometimes, each guarded
            let per_value = rng.random_bool(0.5);
            let mut buffers: Vec<Buffer> = vec![];
            let mut shared = vec![];
            let mut views = vec![];
            for v in &vals {
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());

                if v.len() <= 12 {
                    b[4..4 + v.len()].copy_from_slice(v);
                } else {
                    b[4..8].copy_from_slice(&v[..4]);
                    let (idx, off) = if per_value {
                        buffers.push(guarded(v, at_end));
                        (buffers.len() as u32 - 1, 0u32)
                    } else {
                        shared.extend_from_slice(v);
                        (u32::MAX, (shared.len() - v.len()) as u32)
                    };

                    b[8..12].copy_from_slice(&idx.to_le_bytes());
                    b[12..].copy_from_slice(&off.to_le_bytes());
                }

                views.push(b);
            }

            if !per_value {
                buffers.push(guarded(&shared, at_end));
                let last = buffers.len() as u32 - 1;

                for b in &mut views {
                    if u32::from_le_bytes(b[8..12].try_into().unwrap()) == u32::MAX
                        && u32::from_le_bytes(b[..4].try_into().unwrap()) > 12
                    {
                        b[8..12].copy_from_slice(&last.to_le_bytes());
                    }
                }
            }

            let vb: Vec<u8> = views.concat();
            let views = ScalarBuffer::<u128>::from(guarded(&vb, at_end));
            Arc::new(BinaryViewArray::try_new(views, buffers, nulls).unwrap())
        }
    }
}

fn fixed_column(rng: &mut StdRng, dt: &DataType, n: usize, at_end: bool) -> ArrayRef {
    let nulls = validity(rng, n, at_end);
    let distinct = pick(rng, &[1u64, 3, 300, 1 << 20, u64::MAX]);
    let r: u64 = rng.random();
    let base: u64 = pick(rng, &[0, u64::MAX - 100, 1 << 31, r]);
    let ints: Vec<u64> = (0..n)
        .map(|_| base.wrapping_add(rng.random_range(0..distinct)))
        .collect();

    macro_rules! prim {
        ($t:ty, $arr:ty, $conv:expr) => {{
            let conv = $conv;
            let bytes: Vec<u8> = ints.iter().flat_map(|&v| conv(v).to_le_bytes()).collect();
            let values = ScalarBuffer::<$t>::from(guarded(&bytes, at_end));
            Arc::new(<$arr>::try_new(values, nulls).unwrap()) as ArrayRef
        }};
    }

    match dt {
        DataType::Int8 => prim!(i8, Int8Array, |v: u64| v as i8),
        DataType::Int16 => prim!(i16, Int16Array, |v: u64| v as i16),
        DataType::Int32 => prim!(i32, Int32Array, |v: u64| v as i32),
        DataType::UInt32 => prim!(u32, UInt32Array, |v: u64| v as u32),
        DataType::Int64 => prim!(i64, Int64Array, |v: u64| v as i64),
        DataType::UInt64 => prim!(u64, UInt64Array, |v: u64| v),
        DataType::Float32 => prim!(f32, Float32Array, |v: u64| f32::from_bits(v as u32)),
        DataType::Float64 => prim!(f64, Float64Array, |v: u64| f64::from_bits(v)),
        DataType::Float16 => prim!(F16, Float16Array, |v: u64| F16::from_bits(v as u16)),
        DataType::Boolean => {
            let offset = pick(rng, &[0usize, 1, 7, 8, 63, 64, 65]);
            let mut bytes = vec![0u8; (offset + n).div_ceil(8)];
            for (i, v) in ints.iter().enumerate() {
                if v % 3 == 0 {
                    bytes[(offset + i) / 8] |= 1 << ((offset + i) % 8);
                }
            }

            let values = BooleanBuffer::new(guarded(&bytes, at_end), offset, n);
            Arc::new(BooleanArray::new(values, nulls))
        }
        DataType::FixedSizeBinary(w) => {
            let w = *w as usize;
            let bytes: Vec<u8> = ints
                .iter()
                .flat_map(|&v| {
                    let mut b = v.to_be_bytes().repeat(w.div_ceil(8));
                    b.truncate(w);
                    b
                })
                .collect();

            Arc::new(
                FixedSizeBinaryArray::try_new(w as i32, guarded(&bytes, at_end), nulls).unwrap(),
            )
        }
        DataType::Decimal128(p, s) => {
            let bound = 10i128.pow(*p as u32) - 1;
            let bytes: Vec<u8> = ints
                .iter()
                .flat_map(|&v| ((v as i64 as i128) % bound).to_le_bytes())
                .collect();

            let values = ScalarBuffer::<i128>::from(guarded(&bytes, at_end));

            Arc::new(
                Decimal128Array::try_new(values, nulls)
                    .unwrap()
                    .with_precision_and_scale(*p, *s)
                    .unwrap(),
            )
        }
        d => panic!("{d}"),
    }
}

fn props(rng: &mut StdRng) -> WriterProperties {
    let mut b = WriterProperties::builder()
        .set_dictionary_enabled(rng.random_bool(0.6))
        .set_statistics_enabled(pick(
            rng,
            &[
                EnabledStatistics::Page,
                EnabledStatistics::Chunk,
                EnabledStatistics::None,
            ],
        ))
        .set_write_page_header_statistics(rng.random_bool(0.5));

    if rng.random_bool(0.5) {
        b = b.set_data_page_size_limit(pick(rng, &[1, 33, 100, 1000]));
    }

    if rng.random_bool(0.3) {
        b = b.set_dictionary_page_size_limit(pick(rng, &[1, 64, 1000]));
    }

    if rng.random_bool(0.3) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    if rng.random_bool(0.3) {
        b = b.set_compression(pick(
            rng,
            &[Compression::SNAPPY, Compression::ZSTD(ZstdLevel::default())],
        ));
    }

    if rng.random_bool(0.3) {
        b = b.set_statistics_truncate_length(Some(pick(rng, &[1, 8, 9])));
    }

    b.build()
}

#[test]
fn every_input_buffer_ends_at_a_guard_page() {
    let types = [
        DataType::Binary,
        DataType::LargeBinary,
        DataType::BinaryView,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::UInt32,
        DataType::Int64,
        DataType::UInt64,
        DataType::Float32,
        DataType::Float64,
        DataType::Float16,
        DataType::Boolean,
        DataType::FixedSizeBinary(1),
        DataType::FixedSizeBinary(3),
        DataType::FixedSizeBinary(16),
        DataType::FixedSizeBinary(17),
        DataType::FixedSizeBinary(40),
        DataType::Decimal128(25, 2),
    ];
    let start = crate::helpers::seed(0);
    let count = crate::helpers::num_cases(300);

    for seed in start..start + count {
        eprintln!("seed {seed}");
        let mut rng = StdRng::seed_from_u64(seed);
        let at_end = rng.random_bool(0.8);
        let n = pick(
            &mut rng,
            &[0usize, 1, 2, 7, 8, 9, 63, 64, 65, 255, 256, 257, 1000, 4097],
        );

        let dt = types[rng.random_range(0..types.len())].clone();
        let col = if matches!(
            dt,
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView
        ) {
            byte_column(&mut rng, &dt, n, at_end)
        } else {
            fixed_column(&mut rng, &dt, n, at_end)
        };

        // Sliced at both ends sometimes, keeping the guard right after the
        // buffer only for the unsliced end
        let col = match rng.random_range(0..3) {
            0 if n > 2 => col.slice(1, n - 1),
            1 if n > 2 => col.slice(0, n - 1),
            _ => col,
        };

        let schema = Arc::new(Schema::new(vec![Field::new("c", dt, true)]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![col]).unwrap();
        let p = props(&mut rng);
        let mut out = Vec::new();
        let mut w =
            par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(p)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            bytes::Bytes::from(out),
        )
        .unwrap()
        .build()
        .unwrap();

        let got: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
        let got = arrow::compute::concat_batches(
            &got.first()
                .map_or_else(|| Arc::clone(&schema), |b| b.schema()),
            &got,
        )
        .unwrap();

        assert_eq!(
            got.column(0).as_ref(),
            batch.column(0).as_ref(),
            "seed {seed}"
        );
    }
}

/// Reads one byte past a guarded buffer: must crash (run by hand).
#[test]
#[ignore = "crashes the process on purpose"]
fn guard_page_faults() {
    let b = guarded(b"abc", true);
    // SAFETY: deliberately not; the read must fault
    let x = unsafe { std::ptr::read_volatile(b.as_ptr().add(3)) };
    eprintln!("read {x} past the end: the guard does not work");
}
