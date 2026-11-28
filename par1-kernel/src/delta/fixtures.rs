//! Values sections of small pages of files of other writers, with their
//! values as arrow-rs reads them (or, for two pages that arrow-rs refuses,
//! as their bytes spell them out): a check of the decoders on bytes that the
//! encoders of this crate, which share their assumptions, did not write.
//! Taken from the parquet-testing files of arrow-rs and DuckDB named on
//! each.

use arrow_array::OffsetSizeTrait;

use super::decode::{DeltaBitPackDecoder, DeltaValue};
use super::decode_bytes::{DeltaByteArrayDecoder, DeltaLengthDecoder};

/// The `INT64` column `bitwidth4` of `delta_binary_packed.parquet` (arrow-rs
/// parquet-testing), parquet-mr 1.10.0: two blocks of 4 miniblocks of 4
/// bits.
const PARQUET_MR_1_10_INT64: &[u8] = &[
    128, 1, 4, 200, 1, 0, 15, 4, 4, 4, 4, 176, 74, 120, 28, 154, 117, 212, 6, 240, 173, 130, 244,
    57, 87, 221, 169, 221, 137, 65, 151, 227, 232, 1, 210, 160, 33, 24, 192, 137, 137, 224, 149,
    190, 7, 55, 120, 253, 214, 26, 103, 52, 145, 167, 58, 60, 162, 165, 222, 217, 253, 199, 221,
    58, 123, 59, 123, 154, 164, 25, 166, 242, 98, 179, 36, 15, 4, 4, 4, 4, 5, 52, 27, 1, 185, 124,
    134, 243, 35, 42, 155, 37, 26, 36, 126, 36, 239, 167, 221, 185, 23, 58, 215, 67, 120, 220, 255,
    6, 149, 141, 188, 220, 238, 209, 120, 124, 253, 214, 26, 103, 52, 145, 167, 58, 60, 162, 165,
    222,
];
const PARQUET_MR_1_10_INT64_VALUES: &[i64] = &[
    0, -8, -5, -3, -7, -7, -8, -4, -11, -9, -8, -11, -12, -16, -11, -13, -21, -29, -22, -17, -15,
    -21, -21, -25, -18, -17, -22, -23, -26, -21, -16, -15, -13, -8, -3, -2, -2, -9, -13, -14, -13,
    -18, -12, -12, -6, -13, -21, -27, -22, -30, -28, -35, -41, -41, -48, -56, -52, -51, -51, -50,
    -50, -58, -52, -55, -54, -48, -45, -46, -54, -55, -60, -60, -61, -56, -49, -51, -46, -44, -51,
    -52, -54, -58, -63, -70, -69, -70, -68, -66, -71, -67, -72, -78, -76, -79, -77, -71, -66, -65,
    -60, -55, -48, -49, -45, -40, -35, -33, -38, -35, -36, -33, -38, -35, -36, -34, -33, -37, -35,
    -34, -41, -43, -41, -47, -40, -46, -48, -53, -50, -54, -60, -63, -71, -75, -80, -77, -84, -91,
    -99, -98, -95, -91, -92, -94, -94, -99, -92, -97, -103, -101, -107, -104, -103, -106, -112,
    -110, -117, -121, -127, -121, -122, -126, -132, -125, -119, -120, -118, -113, -108, -107, -104,
    -105, -112, -110, -115, -116, -111, -116, -120, -120, -121, -117, -112, -105, -98, -100, -108,
    -111, -110, -105, -105, -101, -98, -94, -89, -83, -77, -84, -79, -79, -80, -76,
];

/// The `BYTE_ARRAY` column `c_preferred_cust_flag` of
/// `delta_encoding_required_column.parquet` (arrow-rs parquet-testing),
/// `DELTA_BYTE_ARRAY`, parquet-mr 1.12.1.
const PARQUET_MR_1_12_FLAGS: &[u8] = &[
    128, 1, 4, 100, 0, 1, 2, 2, 2, 2, 98, 72, 73, 89, 136, 33, 149, 24, 37, 98, 133, 136, 136, 88,
    133, 97, 136, 36, 134, 145, 84, 86, 85, 100, 33, 0, 0, 0, 0, 0, 0, 0, 128, 1, 4, 100, 2, 1, 2,
    2, 2, 2, 72, 98, 97, 81, 34, 137, 21, 146, 133, 72, 37, 34, 34, 82, 37, 73, 34, 134, 36, 25,
    86, 84, 85, 70, 9, 0, 0, 0, 0, 0, 0, 0, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78,
    89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78, 89, 78,
    89, 78, 89, 78, 89, 78, 89,
];
const PARQUET_MR_1_12_FLAGS_VALUES: &[&[u8]] = &[
    b"Y", b"Y", b"N", b"N", b"N", b"Y", b"Y", b"N", b"Y", b"N", b"N", b"Y", b"N", b"Y", b"Y", b"Y",
    b"Y", b"N", b"N", b"Y", b"Y", b"Y", b"N", b"N", b"Y", b"N", b"Y", b"N", b"N", b"Y", b"Y", b"Y",
    b"N", b"Y", b"N", b"N", b"Y", b"Y", b"N", b"N", b"N", b"N", b"N", b"Y", b"Y", b"N", b"N", b"Y",
    b"Y", b"N", b"N", b"Y", b"Y", b"N", b"N", b"N", b"N", b"N", b"N", b"Y", b"Y", b"Y", b"N", b"N",
    b"N", b"Y", b"Y", b"N", b"N", b"Y", b"N", b"N", b"Y", b"Y", b"Y", b"N", b"N", b"N", b"Y", b"N",
    b"N", b"Y", b"N", b"Y", b"N", b"N", b"N", b"N", b"N", b"N", b"N", b"N", b"N", b"Y", b"N", b"N",
    b"N", b"N", b"Y", b"Y",
];

/// The `INT32` column `c_birth_month` of the same file.
const PARQUET_MR_1_12_INT32: &[u8] = &[
    128, 1, 4, 100, 2, 21, 5, 5, 5, 5, 181, 56, 212, 96, 81, 176, 48, 56, 88, 75, 80, 185, 101, 14,
    131, 176, 168, 149, 26, 106, 106, 50, 32, 155, 90, 40, 53, 213, 10, 99, 73, 22, 105, 34, 51,
    206, 141, 185, 0, 140, 34, 85, 131, 96, 98, 108, 25, 247, 78, 36, 11, 42, 183, 196, 114, 49,
    173, 54, 38, 97, 206, 76, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const PARQUET_MR_1_12_INT32_VALUES: &[i32] = &[
    1, 11, 5, 8, 5, 7, 12, 6, 5, 10, 4, 5, 10, 2, 3, 5, 3, 8, 7, 10, 10, 5, 1, 2, 7, 12, 6, 5, 5,
    3, 5, 2, 4, 3, 11, 12, 1, 8, 10, 9, 9, 6, 4, 6, 5, 7, 1, 2, 3, 1, 8, 2, 9, 4, 10, 11, 6, 9, 12,
    4, 12, 12, 1, 6, 12, 3, 1, 11, 6, 3, 8, 6, 7, 8, 8, 3, 6, 10, 6, 12, 5, 5, 10, 9, 12, 12, 3, 3,
    6, 12, 10, 10, 12, 4, 12, 5, 6, 9, 4, 12,
];

/// The `INT64` column `timestamp` of `issue6630_1.parquet` (DuckDB
/// parquet-testing), DuckDB 1.1.3: blocks of 2048 values in 8 miniblocks.
const DUCKDB_INT64: &[u8] = &[
    128, 16, 8, 3, 128, 192, 197, 173, 179, 207, 249, 5, 128, 144, 157, 233, 26, 0, 0, 0, 0, 0, 0,
    0, 0,
];
const DUCKDB_INT64_VALUES: &[i64] = &[1674820800000000, 1674824400000000, 1674828000000000];

/// The `INT64` column `mint` of `issue6990.parquet` (DuckDB parquet-testing),
/// segmentio parquet-go: one value.
const PARQUET_GO_INT64: &[u8] = &[128, 1, 4, 1, 148, 238, 183, 179, 227, 97];
const PARQUET_GO_INT64_VALUES: &[i64] = &[1679788800906];

/// The `BYTE_ARRAY` column `C` of `dbp_small_decimal.parquet` (DuckDB
/// parquet-testing), `DELTA_LENGTH_BYTE_ARRAY`, of a writer that does not
/// name itself.
const UNKNOWN_DLBA: &[u8] = &[
    128, 1, 4, 2, 8, 2, 1, 0, 0, 0, 0, 0, 0, 0, 100, 105, 101, 122, 118, 101, 110, 116, 101,
];
const UNKNOWN_DLBA_VALUES: &[&[u8]] = &[b"diez", b"vente"];

/// The `BYTE_ARRAY` column `type` of `issue10279_delta_encoding.parquet`
/// (DuckDB parquet-testing), `DELTA_BYTE_ARRAY`, parquet-mr 1.13.1.
const PARQUET_MR_1_13_DBA: &[u8] = &[
    128, 1, 4, 2, 0, 2, 0, 0, 0, 0, 128, 1, 4, 2, 18, 1, 0, 0, 0, 0, 77, 73, 78, 95, 86, 65, 76,
    85, 69, 65, 88, 95, 86, 65, 76, 85, 69,
];
const PARQUET_MR_1_13_DBA_VALUES: &[&[u8]] = &[b"MIN_VALUE", b"MAX_VALUE"];

/// The `BYTE_ARRAY` column `s` of `bug10747.parquet` (DuckDB
/// parquet-testing), `DELTA_LENGTH_BYTE_ARRAY`, Arrow C++ 25.0.1: lengths 4
/// and 5 (a first value of 4 and a min delta of 1 in miniblocks of bit width
/// 0, which have no bytes), then `café` cut inside its `é`.
const ARROW_CPP_DLBA: &[u8] = &[
    128, 1, 4, 2, 8, 2, 0, 0, 0, 0, 99, 97, 102, 195, 169, 108, 97, 105, 116,
];
const ARROW_CPP_DLBA_VALUES: &[&[u8]] = &[b"caf\xc3", b"\xa9lait"];

/// The `BYTE_ARRAY` column `X1` of `invalid_utf8_dba.parquet` (DuckDB
/// parquet-testing), `DELTA_BYTE_ARRAY`, Arrow C++ 25.0.1: prefixes 0 and
/// 0, suffixes of 5 and 11 bytes, the first an incomplete character.
const ARROW_CPP_DBA: &[u8] = &[
    128, 1, 4, 2, 0, 0, 0, 0, 0, 0, 128, 1, 4, 2, 10, 12, 0, 0, 0, 0, 84, 82, 69, 76, 195, 104,
    101, 108, 108, 111, 32, 119, 111, 114, 108, 100,
];
const ARROW_CPP_DBA_VALUES: &[&[u8]] = &[b"TREL\xc3", b"hello world"];

/// Decodes the integer section `page` whole, in pieces with skips, and
/// mapped, against `want`.
fn check_ints<T: DeltaValue + PartialEq + std::fmt::Debug>(page: &[u8], want: &[T]) {
    let mut d = DeltaBitPackDecoder::<T>::try_new(page).unwrap();
    assert_eq!(d.len(), want.len());
    assert!(d.end() <= page.len());
    let mut all = Vec::new();
    d.decode(want.len(), &mut all).unwrap();
    assert_eq!(all, want);

    for piece in [1, 3, 31, 32, 33, 100] {
        let mut d = DeltaBitPackDecoder::<T>::try_new(page).unwrap();
        let mut got = Vec::new();
        let mut at = 0;
        while at < want.len() {
            let k = piece.min(want.len() - at);
            match (at / piece) % 3 {
                2 => {
                    d.skip(k).unwrap();
                    got.extend_from_slice(&want[at..at + k]);
                }
                _ => d.decode(k, &mut got).unwrap(),
            }
            at += k;
        }
        assert_eq!(got, want, "pieces of {piece}");
    }
}

#[test]
fn integers_of_other_writers() {
    check_ints(PARQUET_MR_1_10_INT64, PARQUET_MR_1_10_INT64_VALUES);
    check_ints(PARQUET_MR_1_12_INT32, PARQUET_MR_1_12_INT32_VALUES);
    check_ints(DUCKDB_INT64, DUCKDB_INT64_VALUES);
    check_ints(PARQUET_GO_INT64, PARQUET_GO_INT64_VALUES);

    // Narrowed through the map, as a reader casts
    let mut d = DeltaBitPackDecoder::<i32>::try_new(PARQUET_MR_1_12_INT32).unwrap();
    let mut wide = Vec::new();
    d.decode_map(100, &mut wide, i64::from).unwrap();
    let want: Vec<i64> = PARQUET_MR_1_12_INT32_VALUES
        .iter()
        .map(|&v| v.into())
        .collect();
    assert_eq!(wide, want);
}

/// Either byte array decoder of `page`.
enum Bytes<'a> {
    Length(DeltaLengthDecoder<'a>),
    Built(DeltaByteArrayDecoder<'a>),
}

impl<'a> Bytes<'a> {
    fn new(page: &'a [u8], built: bool) -> Self {
        match built {
            true => Self::Built(DeltaByteArrayDecoder::try_new(page).unwrap()),
            false => Self::Length(DeltaLengthDecoder::try_new(page).unwrap()),
        }
    }

    fn offsets<O: OffsetSizeTrait>(
        &mut self,
        n: usize,
        utf8: bool,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> par1_format::errors::Result<usize> {
        match self {
            Self::Length(d) => d.decode_offsets(n, utf8, usize::MAX, offsets, values),
            Self::Built(d) => d.decode_offsets(n, utf8, usize::MAX, offsets, values),
        }
    }

    /// The next `n` values through views, resolved.
    fn views(
        &mut self,
        page: &[u8],
        n: usize,
        utf8: bool,
    ) -> par1_format::errors::Result<Vec<Vec<u8>>> {
        let mut views = Vec::new();
        let data = match self {
            Self::Length(d) => {
                d.decode_views(n, utf8, 0, 0, &mut views)?;
                page.to_vec()
            }
            Self::Built(d) => {
                let mut data = Vec::new();
                d.decode_views(n, utf8, usize::MAX, 0, &mut data, &mut views)?;
                data
            }
        };
        Ok(views
            .iter()
            .map(|&v| {
                let len = v as u32 as usize;
                match len > 12 {
                    true => {
                        let at = (v >> 96) as usize;
                        data[at..at + len].to_vec()
                    }
                    false => v.to_le_bytes()[4..4 + len].to_vec(),
                }
            })
            .collect())
    }
}

/// Decodes the byte array section `page` to offsets and views, whole and a
/// value at a time, against `want`; with `utf8` only if `valid`.
fn check_bytes(page: &[u8], built: bool, want: &[&[u8]], valid: bool) {
    let n = want.len();
    for utf8 in [false, true] {
        let mut d = Bytes::new(page, built);
        let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
        let r = d.offsets(n, utf8, &mut offsets, &mut values);
        if utf8 && !valid {
            assert!(r.is_err());
            assert!(offsets.is_empty() && values.is_empty());
            assert!(Bytes::new(page, built).views(page, n, utf8).is_err());
            continue;
        }
        assert_eq!(r.unwrap(), n);
        let got: Vec<&[u8]> = offsets
            .windows(2)
            .map(|w| &values[w[0] as usize..w[1] as usize])
            .collect();
        assert_eq!(got, want);
        assert_eq!(Bytes::new(page, built).views(page, n, utf8).unwrap(), want);

        let mut d = Bytes::new(page, built);
        let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
        for _ in 0..n {
            assert_eq!(d.offsets(1, utf8, &mut offsets, &mut values).unwrap(), 1);
        }
        assert_eq!(values, want.concat());
    }
}

#[test]
fn byte_arrays_of_other_writers() {
    check_bytes(
        PARQUET_MR_1_12_FLAGS,
        true,
        PARQUET_MR_1_12_FLAGS_VALUES,
        true,
    );
    check_bytes(PARQUET_MR_1_13_DBA, true, PARQUET_MR_1_13_DBA_VALUES, true);
    check_bytes(UNKNOWN_DLBA, false, UNKNOWN_DLBA_VALUES, true);
    check_bytes(ARROW_CPP_DLBA, false, ARROW_CPP_DLBA_VALUES, false);
    check_bytes(ARROW_CPP_DBA, true, ARROW_CPP_DBA_VALUES, false);
}
