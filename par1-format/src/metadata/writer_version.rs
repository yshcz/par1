//! The writer a footer's `created_by` names, for the workarounds of the
//! bugs of old writers.

/// The application and version that a `created_by` string names, parsed as
/// Arrow C++'s `ApplicationVersion` (and parquet-java's `VersionParser`)
/// parse it: `<application>[ version <version>[ (build <name>)]]`, where
/// the version is `<major>[.<minor>[.<patch>[<rest>]]]`.
///
/// Parsing never fails. A version part that is missing or not a number
/// reads as 0, and so does every part after it; a string without
/// ` version ` is all application. So `parquet-mr` is version 0.0.0 of
/// `parquet-mr`, which is older than every release, as Arrow C++ reads it.
///
/// `created_by` is a string from the file: a workaround keyed on it may
/// only choose between two behaviours that are both safe on any input (pad
/// a byte range, decompress a page or not), never relax a check.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WriterVersion {
    application: String,
    version: (u32, u32, u32),
}

impl WriterVersion {
    /// The writer `created_by` names.
    pub fn parse(created_by: &str) -> Self {
        let (application, version) = match created_by.find(" version ") {
            Some(at) => (
                created_by.get(..at).unwrap_or_default(),
                created_by.get(at + " version ".len()..),
            ),
            None => (created_by, None),
        };
        let version = version.map(|v| {
            let v = v.trim_start();
            let v = v.find(" (").and_then(|end| v.get(..end)).unwrap_or(v);
            parse_version(v.trim_end())
        });
        Self {
            application: application.trim().to_string(),
            version: version.unwrap_or_default(),
        }
    }

    /// The writer of a footer whose `created_by` is `created_by`; `None`
    /// (the field is absent) is application `unknown`, as Arrow C++ reads
    /// it.
    pub fn of(created_by: Option<&str>) -> Self {
        Self::parse(created_by.unwrap_or("unknown"))
    }

    /// The name of the application, such as `parquet-mr`.
    pub fn application(&self) -> &str {
        &self.application
    }

    /// The major, minor and patch version.
    pub fn version(&self) -> (u32, u32, u32) {
        self.version
    }

    /// Whether this is `application` at a version before `version`; false
    /// for any other application.
    pub fn is_before(&self, application: &str, version: (u32, u32, u32)) -> bool {
        self.application == application && self.version < version
    }

    /// Whether the writer leaves the dictionary page header out of the
    /// chunk's `total_compressed_size` (and `total_uncompressed_size`):
    /// parquet-mr before 1.2.9 (PARQUET-816, IMPALA-694). A reader reads
    /// some bytes past the chunk, as Arrow C++ and ClickHouse do (100).
    pub fn omits_dictionary_header_from_chunk_size(&self) -> bool {
        self.is_before("parquet-mr", (1, 2, 9))
    }

    /// Whether the writer marks the Data Page v2 it compresses as not
    /// compressed (`is_compressed = false`): parquet-cpp, which Arrow C++
    /// before 3.0 was (ARROW-10353; Arrow C++ calls itself
    /// `parquet-cpp-arrow` since). A reader decompresses every Data Page v2
    /// of such a file with the chunk's codec, as Arrow C++ does.
    pub fn marks_compressed_v2_pages_uncompressed(&self) -> bool {
        self.is_before("parquet-cpp", (2, 0, 0))
    }
}

/// The major, minor and patch of `v`, as Arrow C++ parses them: a part ends
/// at its first non-digit, which must be a `.` for the major and the minor;
/// a part without digits, or followed by anything else, is 0 and ends the
/// parse.
fn parse_version(v: &str) -> (u32, u32, u32) {
    let mut parts = [0u32; 3];
    let mut rest = v;
    for (i, part) in parts.iter_mut().enumerate() {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let (number, after) = rest.split_at(digits);
        let last = i == 2;
        let ends_well = after.is_empty() || last || after.starts_with('.');
        if digits == 0 || !ends_well {
            break;
        }
        // A number too large for a `u32` is the largest one.
        *part = number.parse().unwrap_or(u32::MAX);
        match after.strip_prefix('.') {
            Some(next) if !last => rest = next,
            _ => break,
        }
    }
    parts.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn created_by_parses_as_arrow_cpp_parses_it() {
        for (created_by, application, version) in [
            ("parquet-mr version 1.7.9", "parquet-mr", (1, 7, 9)),
            ("parquet-cpp version 1.0.0", "parquet-cpp", (1, 0, 0)),
            ("", "", (0, 0, 0)),
            (
                "parquet-mr version 1.5.0ab-cdh5.5.0+cd (build abcd)",
                "parquet-mr",
                (1, 5, 0),
            ),
            ("parquet-mr", "parquet-mr", (0, 0, 0)),
            (
                "parquet-mr (build abcd)",
                "parquet-mr (build abcd)",
                (0, 0, 0),
            ),
            ("parquet-mr version ", "parquet-mr", (0, 0, 0)),
            ("parquet-mr version .", "parquet-mr", (0, 0, 0)),
            ("parquet-mr version x1", "parquet-mr", (0, 0, 0)),
            ("parquet-mr version 1", "parquet-mr", (1, 0, 0)),
            ("parquet-mr version 1.", "parquet-mr", (1, 0, 0)),
            ("parquet-mr version 1.7", "parquet-mr", (1, 7, 0)),
            ("parquet-mr version 1.x7", "parquet-mr", (1, 0, 0)),
            ("parquet-mr version 1.7.", "parquet-mr", (1, 7, 0)),
            ("parquet-mr version 1.7.x9", "parquet-mr", (1, 7, 0)),
            (
                "parquet-mr version 1.7.9-cdh5.5.0+cd",
                "parquet-mr",
                (1, 7, 9),
            ),
            ("parquet-mr version 1-SNAPSHOT", "parquet-mr", (0, 0, 0)),
            ("  parquet-mr   version   1.2.8  ", "parquet-mr", (1, 2, 8)),
            (
                "parquet-mr version 1.10.1 (build a89df8f)",
                "parquet-mr",
                (1, 10, 1),
            ),
            (
                "parquet-cpp-arrow version 14.0.2",
                "parquet-cpp-arrow",
                (14, 0, 2),
            ),
            (
                "impala version 1.3.0-INTERNAL (build 8a48ddb)",
                "impala",
                (1, 3, 0),
            ),
            (
                "parquet-mr version 99999999999.1.2",
                "parquet-mr",
                (u32::MAX, 1, 2),
            ),
            ("version 1.2.3", "version 1.2.3", (0, 0, 0)),
            (" version 1.2.3", "", (1, 2, 3)),
            ("a version b version 1.2.3", "a", (0, 0, 0)),
            ("parquet-mr version 1.2.3 (build", "parquet-mr", (1, 2, 3)),
            ("é version 1.ü", "é", (1, 0, 0)),
        ] {
            let v = WriterVersion::parse(created_by);
            assert_eq!(
                (v.application(), v.version()),
                (application, version),
                "{created_by:?}"
            );
        }
        assert_eq!(WriterVersion::of(None).application(), "unknown");
    }

    #[test]
    fn writers_with_bugs() {
        for (created_by, parquet_816, arrow_10353) in [
            (None, false, false),
            (Some(""), false, false),
            (Some("parquet-mr"), true, false),
            (Some("parquet-mr version 1.2.8"), true, false),
            (Some("parquet-mr version 1.2.8 (build abc)"), true, false),
            (Some("parquet-mr version 1.2.9"), false, false),
            (Some("parquet-mr version 1.2.10-SNAPSHOT"), false, false),
            (Some("parquet-mr version 1.2"), true, false),
            (Some("parquet-mr version 2"), false, false),
            (Some("parquet-cpp version 1.5.1-SNAPSHOT"), false, true),
            (Some("parquet-cpp version 1.3.0"), false, true),
            (Some("parquet-cpp"), false, true),
            (Some("parquet-cpp version 2.0.0"), false, false),
            (Some("parquet-cpp-arrow version 2.0.0"), false, false),
            (Some("parquet-cpp-arrow version 14.0.2"), false, false),
            (Some("parquet-rs version 1.0.0"), false, false),
            (Some("impala version 1.2.0"), false, false),
        ] {
            let v = WriterVersion::of(created_by);
            assert_eq!(
                (
                    v.omits_dictionary_header_from_chunk_size(),
                    v.marks_compressed_v2_pages_uncompressed()
                ),
                (parquet_816, arrow_10353),
                "{created_by:?}"
            );
        }
    }
}
