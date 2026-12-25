import { ParquetError } from "../errors.js";

/**
 * Slices `[offset, offset + length)` from an LSB-first packed bitmap.
 * A byte-aligned start allows a shared `subarray`. Otherwise the first bit
 * of the slice must move to bit zero of a new bitmap.
 */
export function sliceBitmap(bitmap: Uint8Array, offset: number, length: number): Uint8Array {
  if (!(bitmap instanceof Uint8Array)) {
    throw new ParquetError("invalid-input", "Expected a Uint8Array bitmap");
  }
  if (
    !Number.isSafeInteger(offset) ||
    offset < 0 ||
    !Number.isSafeInteger(length) ||
    length < 0
  ) {
    throw new ParquetError(
      "invalid-input",
      `Invalid bitmap slice range [${offset}, ${offset + length})`,
    );
  }
  if (length === 0) {
    return new Uint8Array(0);
  }

  const requiredBytes = Math.ceil((offset + length) / 8);
  if (bitmap.byteLength < requiredBytes) {
    throw new ParquetError(
      "invalid-input",
      `Bitmap too short for range [${offset}, ${offset + length}): expected at least ${requiredBytes} bytes, got ${bitmap.byteLength}`,
    );
  }

  const byteStart = Math.floor(offset / 8);
  const bitShift = offset & 7;
  const outBytes = Math.ceil(length / 8);
  if (bitShift === 0) {
    return bitmap.subarray(byteStart, byteStart + outBytes);
  }

  const out = new Uint8Array(outBytes);
  const invShift = 8 - bitShift;
  const lastIdx = outBytes - 1;

  for (let i = 0; i < outBytes; i += 1) {
    const lo = bitmap[byteStart + i]!;
    const hi = bitmap[byteStart + i + 1] ?? 0;
    out[i] = ((lo >>> bitShift) | (hi << invShift)) & 0xff;
  }

  const rem = length & 7;
  if (rem !== 0) {
    out[lastIdx] = out[lastIdx]! & ((1 << rem) - 1);
  }

  return out;
}
