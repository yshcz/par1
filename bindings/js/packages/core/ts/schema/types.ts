/** Temporal precision unit for `timestamp`, `time32`, `time64`, and `duration`. */
export type TimeUnit = "second" | "millisecond" | "microsecond" | "nanosecond";

/** Calendar interval representation unit. */
export type IntervalUnit = "year-month" | "day-time" | "month-day-nano";

/** Signed/unsigned integer key type for dictionary-encoded columns. */
export type DictKeyType =
  | "int8"
  | "int16"
  | "int32"
  | "int64"
  | "uint8"
  | "uint16"
  | "uint32"
  | "uint64";

/** Variable-width binary buffer layout for geospatial columns. */
export type BinaryLayout = "binary" | "large-binary" | "binary-view";

/** Edge interpolation algorithm for Parquet `GEOGRAPHY` columns. */
export type EdgeInterpolationAlgorithm =
  | "spherical"
  | "vincenty"
  | "thomas"
  | "andoyer"
  | "karney";

/** Standalone (non-parameterized) primitive logical type names. */
export type PrimitiveTypeName =
  | "null"
  | "boolean"
  | "int8"
  | "int16"
  | "int32"
  | "int64"
  | "uint8"
  | "uint16"
  | "uint32"
  | "uint64"
  | "float16"
  | "float32"
  | "float64"
  | "date32"
  | "date64"
  | "utf8"
  | "large-utf8"
  | "utf8-view"
  | "binary"
  | "large-binary"
  | "binary-view"
  | "uuid";

/**
 * Logical type of a field. The `kind` tag determines which parameters describe the
 * values, such as the unit of a timestamp or the child fields of a struct.
 */
export type DataType =
  | { readonly kind: PrimitiveTypeName }
  | {
      readonly kind: "timestamp";
      readonly unit: TimeUnit;
      readonly timezone?: string | null | undefined;
    }
  | { readonly kind: "time32"; readonly unit: "second" | "millisecond" }
  | { readonly kind: "time64"; readonly unit: "microsecond" | "nanosecond" }
  | { readonly kind: "duration"; readonly unit: TimeUnit }
  | { readonly kind: "interval"; readonly unit: IntervalUnit }
  | { readonly kind: "decimal32"; readonly precision: number; readonly scale: number }
  | { readonly kind: "decimal64"; readonly precision: number; readonly scale: number }
  | { readonly kind: "decimal128"; readonly precision: number; readonly scale: number }
  | { readonly kind: "decimal256"; readonly precision: number; readonly scale: number }
  | { readonly kind: "fixed-size-binary"; readonly byteWidth: number }
  | {
      readonly kind: "geometry";
      readonly crs?: string | null | undefined;
      readonly layout?: BinaryLayout | undefined;
    }
  | {
      readonly kind: "geography";
      readonly crs?: string | null | undefined;
      readonly algorithm?: EdgeInterpolationAlgorithm | null | undefined;
      readonly layout?: BinaryLayout | undefined;
    }
  | { readonly kind: "list"; readonly item: Field }
  | { readonly kind: "large-list"; readonly item: Field }
  | { readonly kind: "list-view"; readonly item: Field }
  | { readonly kind: "large-list-view"; readonly item: Field }
  | { readonly kind: "fixed-size-list"; readonly item: Field; readonly size: number }
  | { readonly kind: "struct"; readonly fields: readonly Field[] }
  | {
      readonly kind: "map";
      readonly key: Field;
      readonly value: Field;
      readonly keysSorted?: boolean | undefined;
      readonly entriesName?: string | undefined;
      readonly entriesMetadata?: Readonly<Record<string, string>> | undefined;
    }
  | {
      readonly kind: "dictionary";
      readonly key: DictKeyType;
      readonly value: DataType;
      readonly ordered?: boolean | undefined;
    };

/**
 * One named column or nested field. Its logical type and nullability are
 * independent.
 */
export interface Field {
  /** Field name within its enclosing schema or struct. */
  readonly name: string;
  /** Logical type, including any child fields. */
  readonly type: DataType;
  /** Whether the field itself may be null. Child fields have their own nullability. */
  readonly nullable: boolean;
  /**
   * Optional Parquet `field_id`. When both `fieldId` and
   * `metadata["PARQUET:field_id"]` are supplied on input, `fieldId` takes
   * precedence.
   */
  readonly fieldId?: number | undefined;
  /** String annotations attached to this field. */
  readonly metadata?: Readonly<Record<string, string>> | undefined;
}

/**
 * An ordered description of columns shared by readers and writers. A schema from a
 * file can also serve as the requested schema for another read.
 */
export interface Schema {
  /** Top-level fields in column order. */
  readonly fields: readonly Field[];
  /** Schema-wide string annotations. Writers include these in the file metadata. */
  readonly metadata?: Readonly<Record<string, string>> | undefined;
}
