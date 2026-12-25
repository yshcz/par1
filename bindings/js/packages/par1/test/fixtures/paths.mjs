import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const FIXTURES_DIR = dirname(fileURLToPath(import.meta.url));

export const SAMPLE_PATH = join(FIXTURES_DIR, "sample.parquet");
export const EMBEDDINGS_PATH = join(FIXTURES_DIR, "embeddings.parquet");
export const MISSING_PATH = join(FIXTURES_DIR, "missing.parquet");
export const SAMPLE_BYTES = new Uint8Array(readFileSync(SAMPLE_PATH));
export const EMBEDDINGS_BYTES = new Uint8Array(readFileSync(EMBEDDINGS_PATH));

export function concatChunks(chunks) {
  const total = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const out = new Uint8Array(total);
  let offset = 0;

  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }

  return out;
}
