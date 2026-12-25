import { p, schema } from "../../ts/index.js";

export const events = schema({
  id: p.int64(),
  city: p.utf8().nullable(),
  embedding: p.fixedList(p.float32(), 4),
  nullableEmb: p.fixedList(p.float32().nullable(), 4),
  labels: p.fixedList(p.utf8(), 2),
  attrs: p.map(p.utf8(), p.int32()),
  createdAt: p.timestamp("microsecond", "UTC"),
  day: p.date32(),
  price: p.decimal128(18, 2),
  uid: p.uuid(),
  nested: p.struct({
    code: p.int32(),
    inner: p.struct({
      flag: p.boolean(),
    }),
  }),
});

export type EventRow = p.input<typeof events>;

export const validRow: EventRow = {
  id: 1n,
  city: null,
  embedding: new Float32Array(4),
  nullableEmb: [1, null, 3, 4],
  labels: ["a", "b"],
  attrs: { env: 1 },
  createdAt: new Date(),
  day: new Date(),
  price: "12.34",
  uid: "10111213-1415-1617-1819-1a1b1c1d1e1f",
  nested: { code: 200, inner: { flag: true } },
};
