import { copyFileSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { resolveNativeTarget } from "./platform.mjs";

const PACKAGES = {
  par1: { dir: "par1", prefix: "par1" },
  reader: { dir: "reader", prefix: "par1-reader" },
  writer: { dir: "writer", prefix: "par1-writer" },
};

const argv = process.argv.slice(2);
let profile = "debug";
let pkgKey = "par1";

for (let i = 0; i < argv.length; i += 1) {
  const arg = argv[i];
  if (arg === "--release") {
    profile = "release";
  } else if (arg === "--package") {
    pkgKey = argv[i + 1] ?? "";
    i += 1;
  } else if (arg.startsWith("--package=")) {
    pkgKey = arg.slice("--package=".length);
  } else {
    console.error(`Unknown argument: ${arg}`);
    process.exit(2);
  }
}

const pkgSpec = PACKAGES[pkgKey];
if (!pkgSpec) {
  console.error(`Unknown package ${JSON.stringify(pkgKey)}; expected one of: ${Object.keys(PACKAGES).join(", ")}`);
  process.exit(2);
}

const jsRoot = dirname(dirname(fileURLToPath(import.meta.url)));

let target;
try {
  target = resolveNativeTarget();
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
}

const targetDir = process.env.CARGO_TARGET_DIR
  ? resolve(process.env.CARGO_TARGET_DIR)
  : join(jsRoot, "native", "target");
const src = join(targetDir, profile, target.libName);
if (!existsSync(src)) {
  console.error(`Built library not found at ${src}`);
  process.exit(1);
}

const dst = join(jsRoot, "packages", pkgSpec.dir, `${pkgSpec.prefix}.${target.triple}.node`);
copyFileSync(src, dst);
console.log(`Staged ${dst}`);
