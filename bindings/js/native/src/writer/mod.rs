mod input;
mod options;
#[expect(
    clippy::module_inception,
    reason = "keeps writer bindings grouped cleanly under src/writer/"
)]
mod writer;
