import type { AnyFieldDef, FieldDef, TypedSchema } from "./field.js";
import type { Schema } from "./types.js";
import type { MaterializeOptions } from "../types.js";

type ReadInt64Tag = {
  readonly __par1Read: "int64";
};

type ReadDate32Tag = {
  readonly __par1Read: "date32";
};

type ReadTimestampTag = {
  readonly __par1Read: "timestamp";
};

type ReadDecimalTag = {
  readonly __par1Read: "decimal";
};

type ReadUuidTag = {
  readonly __par1Read: "uuid";
};

type ReadListTag<TItem> = {
  readonly __par1Read: "list";
  readonly item: TItem;
};

type ReadFixedListTag<TItem, TFlatArray> = {
  readonly __par1Read: "fixed-list";
  readonly item: TItem;
  readonly flat: TFlatArray;
};

type ReadStructTag<TFields> = {
  readonly __par1Read: "struct";
  readonly fields: TFields;
};

type ReadMapTag<TKey, TVal> = {
  readonly __par1Read: "map";
  readonly key: TKey;
  readonly value: TVal;
};

type ReadDictTag<TVal> = {
  readonly __par1Read: "dict";
  readonly value: TVal;
};

type IsAny<T> = 0 extends 1 & T ? true : false;

type EffectiveMode<TMode, TDefault> = [Exclude<TMode, undefined>] extends [never]
  ? TDefault
  : undefined extends TMode
    ? Exclude<TMode, undefined> | TDefault
    : Exclude<TMode, undefined>;

type ModeOf<TModes extends MaterializeOptions, K extends keyof MaterializeOptions, TDefault> =
  K extends keyof TModes ? EffectiveMode<TModes[K], TDefault> : TDefault;

type ResolveInt64Mode<M> = M extends "number" | "number-lossy"
  ? number
  : M extends "string"
    ? string
    : bigint;

type ResolveDate32Mode<M> = M extends "date" ? Date : number;

type ResolveTimestampMode<M> = M extends "date"
  ? Date
  : M extends "number"
    ? number
    : bigint;

type ResolveDecimalMode<M> = M extends "number"
  ? number
  : M extends "bigint"
    ? bigint
    : M extends "raw"
      ? Uint8Array
      : string;

type ResolveUuidMode<M> = M extends "bytes" ? Uint8Array : string;

type ResolveReadType<TRead, TModes extends MaterializeOptions = {}> =
  TRead extends ReadInt64Tag
    ? ResolveInt64Mode<ModeOf<TModes, "int64", "bigint">>
    : TRead extends ReadDate32Tag
      ? ResolveDate32Mode<ModeOf<TModes, "timestamps", "bigint">>
      : TRead extends ReadTimestampTag
        ? ResolveTimestampMode<ModeOf<TModes, "timestamps", "bigint">>
        : TRead extends ReadDecimalTag
          ? ResolveDecimalMode<ModeOf<TModes, "decimal", "string">>
          : TRead extends ReadUuidTag
            ? ResolveUuidMode<ModeOf<TModes, "uuid", "string">>
            : TRead extends ReadDictTag<infer TVal>
              ? ResolveReadType<TVal, TModes>
              : TRead extends ReadListTag<infer TItem>
                ? ResolveReadType<TItem, TModes>[]
                : TRead extends ReadFixedListTag<infer TItem, infer TFlat>
                  ? [TFlat] extends [never]
                    ? ResolveReadType<TItem, TModes>[]
                    : null extends TItem
                      ? TFlat | ResolveReadType<TItem, TModes>[]
                      : TFlat
                  : TRead extends ReadStructTag<infer TFields>
                    ? {
                        [K in keyof TFields]: TFields[K] extends FieldDef<any, any, any, infer R>
                          ? ResolveReadType<R, TModes>
                          : unknown;
                      }
                    : TRead extends ReadMapTag<infer TKey, infer TVal>
                      ? Map<ResolveReadType<TKey, TModes>, ResolveReadType<TVal, TModes>>
                      : TRead;

type NestedColumnsOf<
  TFields extends Readonly<Record<string, AnyFieldDef>>,
  TPrefix extends string = "",
> = IsAny<TFields> extends true
  ? string
  : string extends keyof TFields
    ? string
    : {
        [K in Extract<keyof TFields, string>]: TFields[K] extends FieldDef<
          any,
          infer TNested,
          any,
          any
        >
          ? [TNested] extends [never]
            ? `${TPrefix}${K}`
            : IsAny<TNested> extends true
              ? `${TPrefix}${K}`
              : `${TPrefix}${K}` | NestedColumnsOf<TNested, `${TPrefix}${K}.`>
          : `${TPrefix}${K}`;
      }[Extract<keyof TFields, string>];

/**
 * Top-level names and dotted paths through nested structs. A runtime-only schema
 * accepts any string.
 */
export type ColumnsOf<S extends Schema> =
  S extends TypedSchema<infer TFields> ? NestedColumnsOf<TFields> : string;

/**
 * The row accepted by a writer for schema `S`, also available as `p.input<S>`.
 * Nullable fields can hold null and remain required properties of the row.
 */
export type InferWriteRow<S extends Schema> =
  S extends TypedSchema<infer TFields>
    ? IsAny<TFields> extends true
      ? Record<string, unknown>
      : string extends keyof TFields
        ? Record<string, unknown>
        : {
            [K in keyof TFields]: TFields[K] extends FieldDef<infer V, any, any, any> ? V : unknown;
          }
    : Record<string, unknown>;

/**
 * The row returned for schema `S` after conversion to JavaScript values. The
 * optional second type argument selects the same conversions as
 * {@link MaterializeOptions}. Its default matches a read with no conversion options.
 *
 * `p.infer` and `p.output` are aliases for this type.
 */
export type InferReadRow<
  S extends Schema,
  TModes extends MaterializeOptions | undefined = {},
> = S extends TypedSchema<infer TFields>
  ? IsAny<TFields> extends true
    ? Record<string, unknown>
    : string extends keyof TFields
      ? Record<string, unknown>
      : TModes extends undefined
        ? {
            [K in keyof TFields]: TFields[K] extends FieldDef<any, any, any, infer TRead>
              ? ResolveReadType<TRead, {}>
              : unknown;
          }
        : TModes extends MaterializeOptions
          ? {
              [K in keyof TFields]: TFields[K] extends FieldDef<any, any, any, infer TRead>
                ? ResolveReadType<TRead, TModes>
                : unknown;
            }
          : never
  : Record<string, unknown>;

export type {
  /**
   * The row returned on read. `p.infer<typeof events>` is equivalent to
   * `p.output<typeof events>`.
   */
  InferReadRow as infer,
  /**
   * The row returned on read, with optional conversion settings.
   * For example, `p.output<typeof events, { int64: "string" }>` represents
   * 64-bit integers as strings.
   */
  InferReadRow as output,
  /**
   * The row accepted on write. For example, `p.input<typeof events>` allows safe
   * integer numbers for int64 fields.
   */
  InferWriteRow as input,
};
