//! dictionary-keyed and nested byte input whose buffers (entry data, entry
//! offsets, views, keys) end exactly at an inaccessible page, written with
//! statistics through every byte path (dictionary, PLAIN, delta), checked by reading
//! back and by the invariants checker. `PAR1_SEED` / `PAR1_CASES` set the seeds.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use helpers::pick;
use parquet::basic::Encoding;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn getpagesize() -> i32;
}

#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: i32 = 0x20;
const MAP_PRIVATE: i32 = 0x02;

/// A buffer of `bytes` whose last byte is the last before an inaccessible page; the
/// mapping is leaked.
fn guarded(bytes: &[u8]) -> Buffer {
    // SAFETY: libc calls on a fresh anonymous mapping, never unmapped
    unsafe {
        let page = getpagesize() as usize;
        let len = (bytes.len().div_ceil(page).max(1) + 1) * page;
        let base = mmap(std::ptr::null_mut(), len, 3, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert!(!base.is_null() && base as isize != -1);
        assert_eq!(mprotect(base.add(len - page), page, 0), 0);

        // Page ends are aligned, and every typed buffer here is a whole number of its items
        let start = base.add(len - page - bytes.len());
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), start, bytes.len());
        let ptr = std::ptr::NonNull::new(start).unwrap();
        Buffer::from_custom_allocation(ptr, bytes.len(), Arc::new(()))
    }
}

fn values(rng: &mut StdRng, n: usize, utf8: bool) -> Vec<Vec<u8>> {
    let alpha: &[u8] = if utf8 { b"ab\0" } else { &[0, 0xFF, b'a'] };
    let base: Vec<u8> = (0..80)
        .map(|_| alpha[rng.random_range(0..alpha.len())])
        .collect();

    (0..n)
        .map(|_| {
            let p = pick(
                rng,
                &[0usize, 1, 7, 8, 9, 15, 16, 17, 24, 33, 48, 64, 65, 70],
            );

            let mut v = base[..p].to_vec();
            let t = rng.random_range(0..4);
            v.extend((0..t).map(|_| alpha[rng.random_range(0..alpha.len())]));
            v
        })
        .collect()
}

fn entries(rng: &mut StdRng, dt: &DataType, d: usize) -> ArrayRef {
    let vals = values(rng, d, helpers::is_utf8(dt));

    match dt {
        DataType::Binary | DataType::Utf8 => {
            let mut data = vec![];
            let mut offs = vec![0i32];
            for v in &vals {
                data.extend_from_slice(v);
                offs.push(data.len() as i32);
            }

            let o: Vec<u8> = offs.iter().flat_map(|x| x.to_le_bytes()).collect();
            let o = OffsetBuffer::new(ScalarBuffer::<i32>::from(guarded(&o)));
            let data = guarded(&data);

            if *dt == DataType::Utf8 {
                Arc::new(StringArray::try_new(o, data, None).unwrap())
            } else {
                Arc::new(BinaryArray::try_new(o, data, None).unwrap())
            }
        }
        _ => {
            let mut shared = vec![];
            let mut views = vec![];
            for v in &vals {
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());

                if v.len() <= 12 {
                    b[4..4 + v.len()].copy_from_slice(v);
                } else {
                    b[4..8].copy_from_slice(&v[..4]);
                    b[12..].copy_from_slice(&(shared.len() as u32).to_le_bytes());
                    shared.extend_from_slice(v);
                }

                views.push(b);
            }

            let vb: Vec<u8> = views.concat();
            let views = ScalarBuffer::<u128>::from(guarded(&vb));
            Arc::new(BinaryViewArray::try_new(views, vec![guarded(&shared)], None).unwrap())
        }
    }
}

fn case(seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x6735);
    let vt =
        [DataType::Binary, DataType::Utf8, DataType::BinaryView][rng.random_range(0..3)].clone();
    let d = pick(&mut rng, &[1usize, 2, 9, 100, 300]);
    let e = entries(&mut rng, &vt, d);
    let n = pick(&mut rng, &[1usize, 5, 64, 257, 2000]);
    let nulls = rng.random_bool(0.5);
    let keys: Vec<u8> = (0..n)
        .flat_map(|_| (rng.random_range(0..d) as u32).to_le_bytes())
        .collect();

    let validity = nulls.then(|| {
        arrow::buffer::NullBuffer::from((0..n).map(|_| rng.random_bool(0.6)).collect::<Vec<_>>())
    });

    let keys = UInt32Array::new(ScalarBuffer::from(guarded(&keys)), validity);
    let dict: ArrayRef = Arc::new(DictionaryArray::<UInt32Type>::try_new(keys, e).unwrap());
    let col: ArrayRef = if rng.random_bool(0.4) {
        // as the items of lists of 0..3
        let mut offs = vec![0i32];
        while (*offs.last().unwrap() as usize) < n {
            let l = rng
                .random_range(0..4)
                .min(n - *offs.last().unwrap() as usize);
            offs.push(offs.last().unwrap() + l as i32);
        }

        let f = Arc::new(Field::new_list_field(dict.data_type().clone(), true));

        Arc::new(ListArray::new(
            f,
            OffsetBuffer::new(offs.into()),
            dict,
            None,
        ))
    } else {
        dict
    };

    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        col.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![col]).unwrap();
    let mut b = WriterProperties::builder().set_statistics_enabled(pick(
        &mut rng,
        &[EnabledStatistics::Page, EnabledStatistics::Chunk],
    ));

    if rng.random_bool(0.4) {
        b = b.set_dictionary_enabled(false);
    }

    if rng.random_bool(0.4) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    if rng.random_bool(0.3) {
        b = b.set_dictionary_page_size_limit(pick(&mut rng, &[1, 200]));
    }

    if rng.random_bool(0.3) {
        b = b.set_data_page_row_count_limit(pick(&mut rng, &[1, 7, 100]));
    }

    if rng.random_bool(0.3) {
        let enc = pick(
            &mut rng,
            &[
                Encoding::PLAIN,
                Encoding::DELTA_LENGTH_BYTE_ARRAY,
                Encoding::DELTA_BYTE_ARRAY,
            ],
        );

        b = b.set_encoding(enc);
    }

    let p = b.build();
    invariants::reference::compare_with_reference(&schema, &[batch], &p)
}

#[test]
fn keyed_byte_input_at_guard_pages() {
    invariants::reference::run_seeds(helpers::seed(0), helpers::num_cases(300), case);
}
