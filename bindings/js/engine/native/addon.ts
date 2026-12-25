import type { CompiledFeatures } from "@par1/core";

/** Minimal N-API addon surface shared by all native package variants. */
export interface NativeBaseAddon {
  version(): string;
  compiledFeatures(): CompiledFeatures;
}
