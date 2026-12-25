import {
  ParquetError,
  int32,
  int64,
  isParquetError,
  map,
  nullType,
  schema,
  string,
  struct,
  utf8,
  type AnyFieldDef,
  type AsyncReadSource,
  type AsyncWriteSink,
  type ColumnBatch,
  type ColumnsOf,
  type DictColumnViewOf,
  type InferReadRow,
  type InferWriteRow,
  type IoHints,
  type MaterializeOptions,
  type ParquetErrorCode,
  type PrimitiveColumnViewOf,
  type ReadSourceBase,
  type SizedReadSource,
  type SuffixReadResult,
  type SuffixReadSource,
  type TypedSchema,
  type infer as Infer,
  type input as Input,
  type output as Output,
} from "../ts/index.js";

const events = schema({
  id: int64(),
  city: string().nullable(),
  meta: struct({
    region: utf8(),
    tier: int32().nullable(),
  }),
});

type EventRead = Infer<typeof events>;
type EventOutput = Output<typeof events, { int64: "string" }>;
type EventWrite = Input<typeof events>;
type EventCols = ColumnsOf<typeof events>;

const _readRow: EventRead = { id: 1n, city: null, meta: { region: "kr", tier: 1 } };
const _strRow: EventOutput = { id: "1", city: "Seoul", meta: { region: "kr", tier: null } };
const _writeRow: EventWrite = { id: 1, city: null, meta: { region: "kr", tier: 2 } };
const _colPath: EventCols = "meta.region";
const _compat1: InferReadRow<typeof events> = _readRow;
const _compat2: InferWriteRow<typeof events> = _writeRow;

const _err = new ParquetError("io", "failed");
const _code: ParquetErrorCode = _err.code;
const _checked: boolean = isParquetError(_err);

const _hints: IoHints = { preset: "remote", coalesceGap: 64 * 1024 };
const _source: AsyncReadSource = {
  byteLength: 100,
  hints: _hints,
  async readAt(_offset, length) {
    return new Uint8Array(length);
  },
  async readSuffix(length): Promise<SuffixReadResult> {
    return { fileSize: 100, data: new Uint8Array(length) };
  },
};
const _sink: AsyncWriteSink = {
  async write(_chunk) {},
  async close() {},
  async abort() {},
};

declare const batch: ColumnBatch<typeof events>;
const _batchSchema: TypedSchema<any> = batch.schema;

// @ts-expect-error AsyncReadSource requires byteLength or readSuffix
const _invalidSource: AsyncReadSource = {
  async readAt(_offset, length) {
    return new Uint8Array(length);
  },
};
const _anyField: AnyFieldDef = int32();
const _fieldBag = { id: int64(), name: string().nullable() } satisfies Record<string, AnyFieldDef>;
// @ts-expect-error map key must be non-nullable
map(string().nullable(), int32());
// @ts-expect-error nullType cannot be a map key
map(nullType(), int32());
type _SourceTypes = [ReadSourceBase, SizedReadSource, SuffixReadSource];
const _srcMarker: _SourceTypes | null = null;

// @ts-expect-error spreading a TypedSchema strips TypedSchemaBrand
const _spreadNotTyped: typeof events = { ...events, fields: events.fields.slice(0, 1) };
// @ts-expect-error phantom schema brand method must not be callable
events["~par1Schema"]();
// @ts-expect-error phantom batch brand method must not be callable
batch["~par1Batch"]();

function convertRows<const M extends MaterializeOptions>(opts: M) {
  return batch.toRows(opts);
}
const _convertedId: string = convertRows({ int64: "string" })[0]!.id;
type _ViewHelpers = [PrimitiveColumnViewOf<"int32">, DictColumnViewOf<"int32">];
const _viewMarker: _ViewHelpers | null = null;

void [
  _readRow,
  _strRow,
  _writeRow,
  _colPath,
  _compat1,
  _compat2,
  _code,
  _checked,
  _source,
  _sink,
  _batchSchema,
  _invalidSource,
  _anyField,
  _fieldBag,
  _srcMarker,
  _spreadNotTyped,
  _convertedId,
  _viewMarker,
];
