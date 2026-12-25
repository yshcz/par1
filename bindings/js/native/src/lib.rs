#[cfg(feature = "reader")]
mod error;
#[cfg(feature = "reader")]
mod reader;
#[cfg(feature = "reader")]
mod schema;

use napi_derive::napi;

/// Feature flags compiled into the loaded native addon.
#[napi(object)]
pub struct NativeCompiledFeatures {
    pub reader: bool,
    pub writer: bool,
    pub codecs: Vec<String>,
}

/// Returns the crate version of the loaded `@par1/par1` native addon.
#[napi]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

/// Reports which `par1` features and compression codecs are enabled in this
/// native build.
#[napi]
pub fn compiled_features() -> NativeCompiledFeatures {
    let mut codecs = Vec::new();
    if cfg!(any(feature = "reader", feature = "writer")) {
        if cfg!(feature = "snap") {
            codecs.push("snappy".to_owned());
        }
        if cfg!(feature = "brotli") {
            codecs.push("brotli".to_owned());
        }
        if cfg!(any(
            feature = "flate2-zlib-rs",
            feature = "flate2-rust_backend"
        )) {
            codecs.push("gzip".to_owned());
        }
        if cfg!(feature = "lz4") {
            codecs.push("lz4".to_owned());
        }
        if cfg!(feature = "zstd") {
            codecs.push("zstd".to_owned());
        }
    }
    NativeCompiledFeatures {
        reader: cfg!(feature = "reader"),
        writer: cfg!(feature = "writer"),
        codecs,
    }
}
