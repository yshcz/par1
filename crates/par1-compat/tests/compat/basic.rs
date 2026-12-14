//! Enums, unions and errors.

use par1_compat::*;
use par1_format::errors::ParquetError;
use par1_format::types::{
    BoundaryOrder, BrotliLevel, ColumnOrder, Compression, CompressionCodec, ConvertedType,
    EdgeInterpolationAlgorithm, Encoding, EncodingMask, GzipLevel, LogicalType, PageType,
    PhysicalType, Repetition, SortOrder, TimeUnit, ZstdLevel,
};
use parquet::basic as pq;
use parquet::errors::ParquetError as PqError;

/// Asserts that a closed enum converts to the `parquet` variant of the same
/// code and name, and back, for every variant of both.
macro_rules! assert_closed_enum {
    ($native:ty, $reference:ty, $to:ident, $from:ident) => {{
        assert_eq!(<$native>::VARIANTS.len(), <$reference>::VARIANTS.len());
        for &n in <$native>::VARIANTS {
            let o = $to(n);
            assert_eq!(i32::from(n), o as i32);
            assert_eq!(n.to_string(), o.to_string());
            assert_eq!($from(o), n);
        }
        for &o in <$reference>::VARIANTS {
            assert_eq!($to($from(o)), o);
        }
    }};
}

#[test]
fn closed_enums_convert_by_code() {
    assert_closed_enum!(
        PhysicalType,
        pq::Type,
        physical_type_to_parquet,
        physical_type_from_parquet
    );
    assert_closed_enum!(
        Repetition,
        pq::Repetition,
        repetition_to_parquet,
        repetition_from_parquet
    );
    assert_closed_enum!(
        Encoding,
        pq::Encoding,
        encoding_to_parquet,
        encoding_from_parquet
    );
    assert_closed_enum!(
        PageType,
        pq::PageType,
        page_type_to_parquet,
        page_type_from_parquet
    );
    assert_closed_enum!(
        BoundaryOrder,
        pq::BoundaryOrder,
        boundary_order_to_parquet,
        boundary_order_from_parquet
    );
}

#[test]
fn converted_types_convert_except_unknown_codes() {
    assert_eq!(
        converted_type_to_parquet(None).unwrap(),
        pq::ConvertedType::NONE
    );
    assert_eq!(converted_type_from_parquet(pq::ConvertedType::NONE), None);
    for &n in ConvertedType::VARIANTS {
        let o = converted_type_to_parquet(Some(n)).unwrap();
        assert_eq!(i32::from(n), o as i32);
        assert_eq!(n.to_string(), o.to_string());
        assert_eq!(converted_type_from_parquet(o), Some(n));
    }
    for &o in pq::ConvertedType::VARIANTS {
        let n = converted_type_from_parquet(o);
        assert_eq!(converted_type_to_parquet(n).unwrap(), o);
    }
    let e = converted_type_to_parquet(Some(ConvertedType::_Unknown(77))).unwrap_err();
    assert!(e.to_string().contains("77"), "{e}");
}

#[test]
fn encoding_masks_keep_every_bit() {
    for bits in 0..(1 << 11) {
        let Ok(n) = EncodingMask::try_new(bits) else {
            assert!(pq::EncodingMask::try_new(bits).is_err());
            continue;
        };
        let o = encoding_mask_to_parquet(n);
        assert_eq!(o.as_i32(), bits);
        assert_eq!(encoding_mask_from_parquet(o), n);
    }
}

#[test]
fn compression_keeps_codec_and_level() {
    let mut codecs = vec![
        Compression::UNCOMPRESSED,
        Compression::SNAPPY,
        Compression::LZO,
        Compression::LZ4,
        Compression::LZ4_RAW,
    ];
    codecs.extend((0..=9).map(|l| Compression::GZIP(GzipLevel::try_new(l).unwrap())));
    codecs.extend((0..=11).map(|l| Compression::BROTLI(BrotliLevel::try_new(l).unwrap())));
    codecs.extend(
        [-131_072, -7, 0, 1, 3, 22].map(|l| Compression::ZSTD(ZstdLevel::try_new(l).unwrap())),
    );
    for n in codecs {
        let o = compression_to_parquet(n).unwrap();
        assert_eq!(format!("{n:?}"), format!("{o:?}"));
        assert_eq!(compression_from_parquet(o).unwrap(), n);
    }
    for &c in CompressionCodec::VARIANTS {
        let o = compression_codec_to_parquet(c);
        assert_eq!(compression_to_parquet(Compression::from(c)).unwrap(), o);
        assert_eq!(compression_codec_from_parquet(o), c);
    }
}

fn logical_types() -> Vec<LogicalType> {
    let mut v = vec![
        LogicalType::String,
        LogicalType::Map,
        LogicalType::List,
        LogicalType::Enum,
        LogicalType::decimal(0, 1),
        LogicalType::decimal(10, 38),
        LogicalType::Date,
        LogicalType::Unknown,
        LogicalType::Json,
        LogicalType::Bson,
        LogicalType::Uuid,
        LogicalType::Float16,
        LogicalType::variant(None),
        LogicalType::variant(Some(1)),
        LogicalType::geometry(None),
        LogicalType::geometry(Some("srid:4326".to_string())),
        LogicalType::geography(None, None),
        LogicalType::File,
        LogicalType::_Unknown { field_id: 99 },
    ];
    for a in [
        EdgeInterpolationAlgorithm::SPHERICAL,
        EdgeInterpolationAlgorithm::VINCENTY,
        EdgeInterpolationAlgorithm::THOMAS,
        EdgeInterpolationAlgorithm::ANDOYER,
        EdgeInterpolationAlgorithm::KARNEY,
        EdgeInterpolationAlgorithm::_Unknown(9),
    ] {
        v.push(LogicalType::geography(Some("crs".to_string()), Some(a)));
    }
    for unit in [TimeUnit::MILLIS, TimeUnit::MICROS, TimeUnit::NANOS] {
        for utc in [false, true] {
            v.push(LogicalType::time(utc, unit));
            v.push(LogicalType::timestamp(utc, unit));
        }
    }
    for width in [8, 16, 32, 64] {
        for signed in [false, true] {
            v.push(LogicalType::integer(width, signed));
        }
    }
    v
}

#[test]
fn logical_types_keep_their_parameters() {
    for n in logical_types() {
        let o = logical_type_to_parquet(&n);
        // The `Debug` text names the same variants and fields in both crates
        // (aside from `is_adjusted_to_utc` vs `parquet`'s `is_adjusted_to_u_t_c`).
        assert_eq!(
            format!("{n:?}").replace("is_adjusted_to_utc", "is_adjusted_to_u_t_c"),
            format!("{o:?}")
        );
        assert_eq!(logical_type_from_parquet(&o), n);
        assert_eq!(logical_type_to_parquet(&logical_type_from_parquet(&o)), o);
    }
}

#[test]
fn sort_and_column_orders_convert() {
    let sorts = [
        SortOrder::SIGNED,
        SortOrder::UNSIGNED,
        SortOrder::UNDEFINED,
        SortOrder::TOTAL_ORDER,
        SortOrder::INT96_TIMESTAMP,
    ];
    let mut orders = vec![
        None,
        Some(ColumnOrder::IEEE_754_TOTAL_ORDER),
        Some(ColumnOrder::INT96_TIMESTAMP_ORDER),
        Some(ColumnOrder::_Unknown),
    ];
    for s in sorts {
        let o = sort_order_to_parquet(s);
        assert_eq!(format!("{s:?}"), format!("{o:?}"));
        assert_eq!(sort_order_from_parquet(o), s);
        orders.push(Some(ColumnOrder::TYPE_DEFINED_ORDER(s)));
    }
    for n in orders {
        let o = column_order_to_parquet(n);
        assert_eq!(column_order_from_parquet(o), n);
        // Without a column order the format leaves the order undefined;
        // `parquet` assumes signed, as legacy writers compared.
        assert_eq!(
            o.sort_order(),
            sort_order_to_parquet(
                n.as_ref()
                    .map_or(SortOrder::SIGNED, ColumnOrder::sort_order)
            )
        );
    }
    for u in [TimeUnit::MILLIS, TimeUnit::MICROS, TimeUnit::NANOS] {
        assert_eq!(time_unit_from_parquet(time_unit_to_parquet(u)), u);
    }
}

#[test]
fn errors_keep_variant_and_message() {
    let native = || {
        vec![
            ParquetError::general("g"),
            ParquetError::nyi("n"),
            ParquetError::eof("e"),
            ParquetError::external(Box::new(std::fmt::Error)),
        ]
    };
    for (n, text) in native()
        .into_iter()
        .zip(native().iter().map(ToString::to_string))
    {
        let o = error_to_parquet(n);
        assert_eq!(o.to_string(), text);
        let back = error_from_parquet(o);
        assert_eq!(back.to_string(), text);
    }
    let arrow = error_to_parquet(ParquetError::invalid_input("a"));
    assert!(matches!(&arrow, PqError::ArrowError(m) if m == "a"));
    let back = error_from_parquet(arrow);
    assert!(
        matches!(back.kind(), par1_format::errors::ParquetErrorKind::InvalidInput(m) if m == "a")
    );
    // `parquet` holds I/O errors in `External`; they come back as `Io`.
    let kind = std::io::ErrorKind::UnexpectedEof;
    let io = error_to_parquet(ParquetError::io(std::io::Error::new(kind, "x")));
    let PqError::External(e) = &io else {
        panic!("{io:?}")
    };
    assert!(
        e.downcast_ref::<std::io::Error>()
            .is_some_and(|e| e.kind() == kind)
    );
    let back = error_from_parquet(io);
    assert!(
        matches!(back.kind(), par1_format::errors::ParquetErrorKind::Io(e) if e.kind() == kind && e.to_string() == "x")
    );
    let back = error_from_parquet(PqError::from(std::io::Error::other("y")));
    assert!(
        matches!(back.kind(), par1_format::errors::ParquetErrorKind::Io(e) if e.to_string() == "y")
    );
    let io = error_to_parquet(ParquetError::external(Box::new(std::io::Error::other("z"))));
    assert!(matches!(
        error_from_parquet(io).kind(),
        par1_format::errors::ParquetErrorKind::Io(_)
    ));

    let crc = ParquetError::checksum_mismatch(4, 1, 2);
    let text = crc.to_string();
    assert!(matches!(error_to_parquet(crc), PqError::General(m) if m == text));

    // The variants without a native counterpart.
    let e = error_from_parquet(PqError::IndexOutOfBound(3, 2));
    assert!(
        matches!(e.kind(), par1_format::errors::ParquetErrorKind::General(m) if m == "Index 3 out of bound: 2")
    );
    let e = error_from_parquet(PqError::NeedMoreData(8));
    assert!(
        matches!(e.kind(), par1_format::errors::ParquetErrorKind::EOF(m) if m == "NeedMoreData: 8")
    );
    let e = error_from_parquet(PqError::NeedMoreDataRange(4..9));
    assert!(
        matches!(e.kind(), par1_format::errors::ParquetErrorKind::EOF(m) if m == "NeedMoreDataRange: 4..9")
    );
}
