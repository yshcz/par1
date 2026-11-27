//! Lists of written files with their lengths and hashes, see `verification/snapshot.rs`.

use std::hash::{DefaultHasher, Hasher};
use std::io::Write;
use std::path::PathBuf;

use parquet::basic::Encoding;
use parquet::file::properties::WriterProperties;

/// `props`, or with `PAR1_SNAPSHOT_PLAIN` set, `props` with PLAIN as the
/// encoding of every column without one of its own: the files of the
/// writer before it had other value encodings.
pub fn plain_if_asked(props: WriterProperties) -> WriterProperties {
    match std::env::var_os("PAR1_SNAPSHOT_PLAIN") {
        Some(_) => props.into_builder().set_encoding(Encoding::PLAIN).build(),
        None => props,
    }
}

/// The list of one snapshot test, written to `PAR1_SNAPSHOT_DIR` when finished.
pub struct Corpus {
    dir: PathBuf,
    list: String,
    lines: Vec<String>,
    keep: Option<String>,
}

impl Corpus {
    pub fn new(list: &str) -> Self {
        let dir = PathBuf::from(std::env::var_os("PAR1_SNAPSHOT_DIR").expect("PAR1_SNAPSHOT_DIR"));
        let keep = std::env::var("PAR1_SNAPSHOT_FILES").ok();

        if keep.is_some() {
            std::fs::create_dir_all(dir.join("files")).unwrap();
        }

        Self {
            dir,
            list: list.to_string(),
            lines: vec![],
            keep,
        }
    }

    /// Records the file `name`, or the error writing it.
    pub fn add(&mut self, name: &str, file: Result<&[u8], String>) {
        match file {
            Ok(bytes) => {
                let mut h = DefaultHasher::new();
                h.write(bytes);
                self.lines
                    .push(format!("{name}\t{}\t{:016x}", bytes.len(), h.finish()));

                if self
                    .keep
                    .as_ref()
                    .is_some_and(|k| name.contains(k.as_str()))
                {
                    let path = self.dir.join("files").join(format!("{name}.parquet"));
                    std::fs::write(path, bytes).unwrap();
                }
            }
            Err(e) => self.lines.push(format!("{name}\tERR\t{e}")),
        }
    }

    pub fn finish(self) {
        let mut out = std::fs::File::create(self.dir.join(&self.list)).unwrap();
        for line in &self.lines {
            writeln!(out, "{line}").unwrap();
        }
        eprintln!("{} files listed in {}", self.lines.len(), self.list);
    }
}
