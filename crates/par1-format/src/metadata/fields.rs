//! Shared Thrift Compact Protocol field identifiers for Parquet metadata structs.

use crate::thrift::FieldType;

/// Encodes a Thrift Compact Protocol short-delta field header byte.
#[inline(always)]
pub(super) const fn short_tag(field: i16, last: u8, ty: FieldType) -> u8 {
    ((field as u8 - last) << 4) | ty as u8
}

/// Encodes a fixed Thrift Compact Protocol short-delta field header byte.
#[inline(always)]
pub(super) const fn tag(field: i16, prev: i16, ty: FieldType) -> u8 {
    short_tag(field, prev as u8, ty)
}

// FileMetaData
pub(super) const FIELD_FM_VERSION: i16 = 1;
pub(super) const FIELD_FM_SCHEMA: i16 = 2;
pub(super) const FIELD_FM_NUM_ROWS: i16 = 3;
pub(super) const FIELD_FM_ROW_GROUPS: i16 = 4;
pub(super) const FIELD_FM_KEY_VALUE_METADATA: i16 = 5;
pub(super) const FIELD_FM_CREATED_BY: i16 = 6;
pub(super) const FIELD_FM_COLUMN_ORDERS: i16 = 7;

// KeyValue
pub(super) const FIELD_KV_KEY: i16 = 1;
pub(super) const FIELD_KV_VALUE: i16 = 2;

// ColumnOrder union
pub(super) const FIELD_CO_TYPE_DEFINED: i16 = 1;
pub(super) const FIELD_CO_IEEE_754: i16 = 2;
pub(super) const FIELD_CO_INT96: i16 = 3;

// RowGroup
pub(super) const FIELD_RG_COLUMNS: i16 = 1;
pub(super) const FIELD_RG_TOTAL_BYTE_SIZE: i16 = 2;
pub(super) const FIELD_RG_NUM_ROWS: i16 = 3;
pub(super) const FIELD_RG_SORTING_COLUMNS: i16 = 4;
pub(super) const FIELD_RG_FILE_OFFSET: i16 = 5;
pub(super) const FIELD_RG_TOTAL_COMPRESSED_SIZE: i16 = 6;
pub(super) const FIELD_RG_ORDINAL: i16 = 7;

// SortingColumn
pub(super) const FIELD_SC_COLUMN_IDX: i16 = 1;
pub(super) const FIELD_SC_DESCENDING: i16 = 2;
pub(super) const FIELD_SC_NULLS_FIRST: i16 = 3;

// ColumnChunk
pub(super) const FIELD_CC_FILE_PATH: i16 = 1;
pub(super) const FIELD_CC_FILE_OFFSET: i16 = 2;
pub(super) const FIELD_CC_META_DATA: i16 = 3;
pub(super) const FIELD_CC_OFFSET_INDEX_OFFSET: i16 = 4;
pub(super) const FIELD_CC_OFFSET_INDEX_LENGTH: i16 = 5;
pub(super) const FIELD_CC_COLUMN_INDEX_OFFSET: i16 = 6;
pub(super) const FIELD_CC_COLUMN_INDEX_LENGTH: i16 = 7;

// ColumnMetaData (field 8 is key_value_metadata, skipped on decode)
pub(super) const FIELD_CM_TYPE: i16 = 1;
pub(super) const FIELD_CM_ENCODINGS: i16 = 2;
pub(super) const FIELD_CM_PATH_IN_SCHEMA: i16 = 3;
pub(super) const FIELD_CM_CODEC: i16 = 4;
pub(super) const FIELD_CM_NUM_VALUES: i16 = 5;
pub(super) const FIELD_CM_UNCOMPRESSED: i16 = 6;
pub(super) const FIELD_CM_COMPRESSED: i16 = 7;
pub(super) const FIELD_CM_DATA_OFFSET: i16 = 9;
pub(super) const FIELD_CM_INDEX_OFFSET: i16 = 10;
pub(super) const FIELD_CM_DICT_OFFSET: i16 = 11;
pub(super) const FIELD_CM_STATISTICS: i16 = 12;
pub(super) const FIELD_CM_ENCODING_STATS: i16 = 13;
pub(super) const FIELD_CM_BLOOM_FILTER_OFFSET: i16 = 14;
pub(super) const FIELD_CM_BLOOM_FILTER_LENGTH: i16 = 15;
pub(super) const FIELD_CM_SIZE_STATISTICS: i16 = 16;
pub(super) const FIELD_CM_GEOSPATIAL_STATISTICS: i16 = 17;

// Statistics
pub(super) const FIELD_STAT_MAX: i16 = 1;
pub(super) const FIELD_STAT_MIN: i16 = 2;
pub(super) const FIELD_STAT_NULL_COUNT: i16 = 3;
pub(super) const FIELD_STAT_DISTINCT_COUNT: i16 = 4;
pub(super) const FIELD_STAT_MAX_VALUE: i16 = 5;
pub(super) const FIELD_STAT_MIN_VALUE: i16 = 6;
pub(super) const FIELD_STAT_IS_MAX_VALUE_EXACT: i16 = 7;
pub(super) const FIELD_STAT_IS_MIN_VALUE_EXACT: i16 = 8;
pub(super) const FIELD_STAT_NAN_COUNT: i16 = 9;

// PageEncodingStats
pub(super) const FIELD_PES_PAGE_TYPE: i16 = 1;
pub(super) const FIELD_PES_ENCODING: i16 = 2;
pub(super) const FIELD_PES_COUNT: i16 = 3;

// SizeStatistics
pub(super) const FIELD_SS_UNENCODED_BYTES: i16 = 1;
pub(super) const FIELD_SS_REP_HISTOGRAM: i16 = 2;
pub(super) const FIELD_SS_DEF_HISTOGRAM: i16 = 3;

// GeospatialStatistics
pub(super) const FIELD_GS_BBOX: i16 = 1;
pub(super) const FIELD_GS_GEOSPATIAL_TYPES: i16 = 2;

// BoundingBox
pub(super) const FIELD_BBOX_XMIN: i16 = 1;
pub(super) const FIELD_BBOX_XMAX: i16 = 2;
pub(super) const FIELD_BBOX_YMIN: i16 = 3;
pub(super) const FIELD_BBOX_YMAX: i16 = 4;
pub(super) const FIELD_BBOX_ZMIN: i16 = 5;
pub(super) const FIELD_BBOX_ZMAX: i16 = 6;
pub(super) const FIELD_BBOX_MMIN: i16 = 7;
pub(super) const FIELD_BBOX_MMAX: i16 = 8;

// SchemaElement
pub(super) const FIELD_SE_TYPE: i16 = 1;
pub(super) const FIELD_SE_TYPE_LENGTH: i16 = 2;
pub(super) const FIELD_SE_REPETITION: i16 = 3;
pub(super) const FIELD_SE_NAME: i16 = 4;
pub(super) const FIELD_SE_NUM_CHILDREN: i16 = 5;
pub(super) const FIELD_SE_CONVERTED_TYPE: i16 = 6;
pub(super) const FIELD_SE_SCALE: i16 = 7;
pub(super) const FIELD_SE_PRECISION: i16 = 8;
pub(super) const FIELD_SE_FIELD_ID: i16 = 9;
pub(super) const FIELD_SE_LOGICAL_TYPE: i16 = 10;

// LogicalType union and member structs (field 9 is unassigned in the Parquet spec)
pub(super) const FIELD_LT_STRING: i16 = 1;
pub(super) const FIELD_LT_MAP: i16 = 2;
pub(super) const FIELD_LT_LIST: i16 = 3;
pub(super) const FIELD_LT_ENUM: i16 = 4;
pub(super) const FIELD_LT_DECIMAL: i16 = 5;
pub(super) const FIELD_LT_DATE: i16 = 6;
pub(super) const FIELD_LT_TIME: i16 = 7;
pub(super) const FIELD_LT_TIMESTAMP: i16 = 8;
pub(super) const FIELD_LT_INTEGER: i16 = 10;
pub(super) const FIELD_LT_UNKNOWN: i16 = 11;
pub(super) const FIELD_LT_JSON: i16 = 12;
pub(super) const FIELD_LT_BSON: i16 = 13;
pub(super) const FIELD_LT_UUID: i16 = 14;
pub(super) const FIELD_LT_FLOAT16: i16 = 15;
pub(super) const FIELD_LT_VARIANT: i16 = 16;
pub(super) const FIELD_LT_GEOMETRY: i16 = 17;
pub(super) const FIELD_LT_GEOGRAPHY: i16 = 18;
pub(super) const FIELD_LT_FILE: i16 = 19;
pub(super) const FIELD_DEC_SCALE: i16 = 1;
pub(super) const FIELD_DEC_PRECISION: i16 = 2;
pub(super) const FIELD_TIME_IS_ADJUSTED_TO_UTC: i16 = 1;
pub(super) const FIELD_TIME_UNIT: i16 = 2;
pub(super) const FIELD_TU_MILLIS: i16 = 1;
pub(super) const FIELD_TU_MICROS: i16 = 2;
pub(super) const FIELD_TU_NANOS: i16 = 3;
pub(super) const FIELD_INT_BIT_WIDTH: i16 = 1;
pub(super) const FIELD_INT_IS_SIGNED: i16 = 2;
pub(super) const FIELD_VAR_VERSION: i16 = 1;
pub(super) const FIELD_GEO_CRS: i16 = 1;
pub(super) const FIELD_GEO_ALGORITHM: i16 = 2;

// ColumnIndex
pub(super) const FIELD_CI_NULL_PAGES: i16 = 1;
pub(super) const FIELD_CI_MIN_VALUES: i16 = 2;
pub(super) const FIELD_CI_MAX_VALUES: i16 = 3;
pub(super) const FIELD_CI_BOUNDARY_ORDER: i16 = 4;
pub(super) const FIELD_CI_NULL_COUNTS: i16 = 5;
pub(super) const FIELD_CI_REP_HISTOGRAMS: i16 = 6;
pub(super) const FIELD_CI_DEF_HISTOGRAMS: i16 = 7;
pub(super) const FIELD_CI_NAN_COUNTS: i16 = 8;

// OffsetIndex
pub(super) const FIELD_OI_PAGE_LOCATIONS: i16 = 1;
pub(super) const FIELD_OI_UNENCODED_BYTES: i16 = 2;

// PageLocation
pub(super) const FIELD_PL_OFFSET: i16 = 1;
pub(super) const FIELD_PL_PAGE_SIZE: i16 = 2;
pub(super) const FIELD_PL_FIRST_ROW: i16 = 3;
