//! Errors of the encoders.

use par1_kernel::delta::{
    DeltaBitPackEncoder, DeltaByteArrayEncoder, DeltaLayout, DeltaLengthEncoder,
};

use super::delta::encode_dbp;
use super::*;

#[test]
fn value_count_mismatch_is_an_error() {
    let mut out = vec![];
    let mut dbp = DeltaBitPackEncoder::<i32>::new(DeltaLayout::default_for::<i32>());
    dbp.begin(3);
    dbp.put(&mut out, &[1, 2]);
    assert!(dbp.finish(&mut out).is_err());

    // The encoder is usable afterwards
    out.clear();
    dbp.begin(2);
    dbp.put(&mut out, &[1, 2]);
    dbp.finish(&mut out).unwrap();
    assert_eq!(
        out,
        encode_dbp(
            &[1i32, 2],
            DeltaLayout::default_for::<i32>(),
            Chunking::Whole
        )
    );

    let data = b"abcdef";
    let mut dlba = DeltaLengthEncoder::new(DeltaLayout::default_for::<i32>());
    dlba.begin(2);
    dlba.put_lengths(&mut out, &[0i32, 2, 5], data).unwrap();
    dlba.put_bytes(&mut out, &[0i32, 2], data).unwrap();
    assert!(dlba.put_lengths(&mut out, &[0i32, 2], data).is_err());
    assert!(dlba.finish(&mut out).is_err());
    assert!(dlba.put_lengths(&mut out, &[0i32, 7], data).is_err());
    assert!(dlba.put_lengths(&mut out, &[3i32, 2], data).is_err());
    assert!(dlba.put_lengths_pairs(&mut out, &[[1, 9]], data).is_err());

    let mut dba = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
    dba.begin(1);
    assert!(dba.put(&mut out, &[0i32, 7], data).is_err());
    assert!(dba.put_fixed(&mut out, data, 4).is_err());
    assert!(dba.put_fixed(&mut out, data, 0).is_err());
    dba.put_fixed(&mut out, data, 3).unwrap();
    assert!(dba.finish(&mut out).is_err());
}
