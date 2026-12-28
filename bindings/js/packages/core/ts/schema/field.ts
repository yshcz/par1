import { freezeDataType, freezeField } from "./freeze.js";
import type {
  BinaryLayout,
  DataType,
  EdgeInterpolationAlgorithm,
  Field,
  Schema,
} from "./types.js";
import type { NumericTypedArray } from "../types.js";

declare abstract class TypedSchemaBrand<
  TFields extends Readonly<Record<string, AnyFieldDef>>,
> {
  // Prototype method with `this: never` (no private/protected) so distinct
  // `@par1/core` patch versions stay structurally compatible, `{ ...schema }`
  // spread drops it, and calling it is rejected at compile time.
  "~par1Schema"(this: never): TFields;
}

/**
 * An immutable description of a field before it receives a name in a schema or
 * struct. Fields are required by default, except for {@link nullType}. Each
 * refinement returns a new definition.
 */
export interface FieldDef<
  TValue = unknown,
  TNested extends Readonly<Record<string, AnyFieldDef>> | never = never,
  TColArray extends NumericTypedArray = never,
  TRead = unknown,
> {
  /** The logical type, including nested fields and type parameters. */
  readonly type: DataType;
  /** Whether a row can supply null for this field. */
  readonly isNullable: boolean;
  /** The explicit Parquet field ID, if assigned. */
  readonly fieldIdValue?: number | undefined;
  /** String annotations attached to this field. */
  readonly fieldMetadata?: Readonly<Record<string, string>> | undefined;
  readonly "~par1Field"?: {
    readonly value: TValue;
    readonly nested: TNested;
    readonly colArray: TColArray;
    readonly read: TRead;
  };
  /**
   * Returns a definition that accepts and returns null in addition to the original
   * values.
   */
  nullable(): FieldDef<TValue | null, TNested, TColArray, TRead | null>;
  /**
   * Returns a definition with this Parquet field ID. A stable ID can identify the
   * same field across renames.
   */
  fieldId(id: number): FieldDef<TValue, TNested, TColArray, TRead>;
  /**
   * Returns a definition whose field annotations are replaced by a frozen copy of
   * `meta`.
   */
  metadata(meta: Readonly<Record<string, string>>): FieldDef<TValue, TNested, TColArray, TRead>;
}

/**
 * Universal supertype accepting any {@link FieldDef} regardless of value type,
 * nesting, or backing typed array (useful for `Record<string, AnyFieldDef>` and
 * reusable schema helpers).
 */
export type AnyFieldDef = FieldDef<any, any, any, any>;

/**
 * A {@link Schema} whose field definitions also determine TypeScript row types and
 * column paths. The runtime representation contains only the schema data.
 */
export interface TypedSchema<
  TFields extends Readonly<Record<string, AnyFieldDef>> = Readonly<
    Record<string, AnyFieldDef>
  >,
> extends Schema, TypedSchemaBrand<TFields> {}

/** Properties of the key-value entries in a map. */
export interface MapFieldOptions {
  /** Whether the keys in each map are already sorted. Defaults to false. */
  readonly keysSorted?: boolean | undefined;
  /** Name of the nested entries field. Defaults to `"entries"`. */
  readonly entriesName?: string | undefined;
  /** String annotations for the entries field. */
  readonly entriesMetadata?: Readonly<Record<string, string>> | undefined;
}

/** Options for a planar `GEOMETRY` field definition. */
export interface GeometryFieldOptions {
  /**
   * Coordinate reference system identifier (for example `"OGC:CRS84"`,
   * `"EPSG:4326"`, PROJJSON text, or `"projjson:<key>"`). Defaults to `null`
   * (`OGC:CRS84` per the Parquet specification).
   */
  readonly crs?: string | null | undefined;
  /**
   * Variable-width binary buffer layout in memory. Defaults to `"binary"`
   * (32-bit offsets).
   */
  readonly layout?: BinaryLayout | undefined;
}

/** Options for a geodesic `GEOGRAPHY` field definition. */
export interface GeographyFieldOptions {
  /**
   * Coordinate reference system identifier. Defaults to `null` (`OGC:CRS84`).
   */
  readonly crs?: string | null | undefined;
  /**
   * Edge interpolation algorithm for geodesic edges. Defaults to `null`
   * (`"spherical"` per the Parquet specification).
   */
  readonly algorithm?: EdgeInterpolationAlgorithm | null | undefined;
  /**
   * Variable-width binary buffer layout in memory. Defaults to `"binary"`
   * (32-bit offsets).
   */
  readonly layout?: BinaryLayout | undefined;
}

export function makeFieldDef<
  TValue,
  TNested extends Readonly<Record<string, AnyFieldDef>> | never = never,
  TColArray extends NumericTypedArray = never,
  TRead = TValue,
>(
  type: DataType,
  isNullable = false,
  fieldIdValue?: number,
  fieldMetadata?: Readonly<Record<string, string>>,
): FieldDef<TValue, TNested, TColArray, TRead> {
  const frozenType = freezeDataType(type);
  const frozenMeta =
    fieldMetadata !== undefined ? Object.freeze({ ...fieldMetadata }) : undefined;

  return Object.freeze({
    type: frozenType,
    isNullable,
    fieldIdValue,
    fieldMetadata: frozenMeta,

    nullable(): FieldDef<TValue | null, TNested, TColArray, TRead | null> {
      return makeFieldDef<TValue | null, TNested, TColArray, TRead | null>(
        frozenType,
        true,
        fieldIdValue,
        frozenMeta,
      );
    },

    fieldId(id: number): FieldDef<TValue, TNested, TColArray, TRead> {
      return makeFieldDef<TValue, TNested, TColArray, TRead>(
        frozenType,
        isNullable,
        id,
        frozenMeta,
      );
    },

    metadata(
      nextMeta: Readonly<Record<string, string>>,
    ): FieldDef<TValue, TNested, TColArray, TRead> {
      return makeFieldDef<TValue, TNested, TColArray, TRead>(frozenType, isNullable, fieldIdValue, {
        ...nextMeta,
      });
    },
  });
}

export function toField(name: string, def: AnyFieldDef): Field {
  const field: {
    name: string;
    type: DataType;
    nullable: boolean;
    fieldId?: number;
    metadata?: Readonly<Record<string, string>>;
  } = {
    name,
    type: def.type,
    nullable: def.isNullable,
  };

  if (def.fieldIdValue !== undefined) {
    field.fieldId = def.fieldIdValue;
  }
  if (def.fieldMetadata !== undefined) {
    field.metadata = def.fieldMetadata;
  }

  return freezeField(field);
}
