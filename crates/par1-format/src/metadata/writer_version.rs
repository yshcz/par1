//! The writer a footer's `created_by` names, for the workarounds of the
//! bugs of old writers.

use std::cmp::Ordering;

use crate::types::PhysicalType;

/// The application and version that a `created_by` string names, parsed as
/// Arrow C++'s `ApplicationVersion` (and parquet-java's `VersionParser`)
/// parse it: `<application>[ version <version>[ (build <name>)]]`, where
/// the version is `<major>[.<minor>[.<patch>[<rest>]]]`.
///
/// Parsing never fails. A version part that is missing or not a number
/// reads as 0, and so does every part after it; a string without
/// ` version ` is all application. So `parquet-mr` is version 0.0.0 of
/// `parquet-mr`, which is older than every release, as Arrow C++ reads it.
/// The version is also kept as written ([`Self::version_text`]), with the
/// prerelease ([`Self::prerelease`]) that the major, minor and patch leave
/// out.
///
/// `created_by` is a string from the file: a workaround keyed on it may
/// only choose between two behaviours that are both safe on any input (pad
/// a byte range, decompress a page or not, ignore statistics or not), never
/// relax a check.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WriterVersion {
    application: String,
    version: (u32, u32, u32),
    version_text: Option<String>,
    corrupt_binary_min_max: bool,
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
        let version_text = version.map(|v| {
            let v = v.trim_start();
            let end = if v.starts_with('(') {
                Some(0)
            } else {
                v.find(" (")
            };
            end.and_then(|end| v.get(..end)).unwrap_or(v).trim_end()
        });
        Self {
            application: application.trim().to_string(),
            version: version_text.map(parse_version).unwrap_or_default(),
            version_text: version_text.filter(|v| !v.is_empty()).map(str::to_string),
            corrupt_binary_min_max: parquet_java_ignores_binary_statistics(created_by),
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

    /// The version as `created_by` writes it, without the ` (build ...)`
    /// part but with everything after the patch: `1.5.0-cdh5.5.0` of
    /// `parquet-mr version 1.5.0-cdh5.5.0 (build abcd)`. `None` without a
    /// version.
    pub fn version_text(&self) -> Option<&str> {
        self.version_text.as_deref()
    }

    /// The prerelease of the version, as parquet-java's `SemanticVersion`
    /// reads it from [`Self::version_text`]
    /// (`<major>.<minor>.<patch>[<unknown>][-<prerelease>][+<build>]`):
    /// `cdh5.5.0` of `1.5.0-cdh5.5.0`, `SNAPSHOT` of `1.8.0rc2-SNAPSHOT`.
    /// `None` without one, or if the version is not such a semantic
    /// version (`1.8`, `1-SNAPSHOT`).
    pub fn prerelease(&self) -> Option<&str> {
        SemanticVersion::parse(self.version_text()?)?.pre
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

    /// Whether the writer may have written a wrong deprecated `min` and
    /// `max` (Thrift `Statistics` fields 2 and 1) for a column of physical
    /// type `physical_type`, so that a reader must ignore them
    /// (PARQUET-251, PARQUET-297), keeping the counts. It decides as
    /// parquet-java's `CorruptStatistics.shouldIgnoreStatistics` does:
    ///
    /// - Only `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` are affected; for any
    ///   other type (`INT96` included) this is false.
    /// - parquet-mr before 1.8.0 wrote wrong binary min and max
    ///   (PARQUET-251), except its Cloudera backport of the fix: versions
    ///   from `1.5.0-cdh5.5.0` up to, not including, `1.5.0`. Versions
    ///   compare as semantic versions, a prerelease (`1.8.0-SNAPSHOT`) or
    ///   anything else after the patch (`1.8.0rc2`) before the release.
    /// - A `created_by` that does not parse, such as an absent or empty one
    ///   (which parquet-mr wrote around the same time, PARQUET-297), one
    ///   without ` version `, or a parquet-mr one whose version is missing
    ///   or not `<major>.<minor>.<patch>...`, is assumed to be such a
    ///   writer.
    ///
    /// The parse is that of parquet-java's `VersionParser` and
    /// `SemanticVersion`, which on edge cases differs from
    /// [`Self::application`] and [`Self::version`] (Arrow C++'s parse):
    /// `parquet-mr version 1.8` is not a semantic version, and neither are
    /// numbers past `i32::MAX`.
    ///
    /// Arrow C++'s `HasCorrectStatistics` instead trusts an absent
    /// `created_by` and has no Cloudera exception. Neither applies to
    /// `min_value` and `max_value` (fields 6 and 5), which writers fixed
    /// long before writing them. Whether deprecated fields of a column can
    /// be trusted also depends on its sort order: old writers compared
    /// every type as signed (PARQUET-686), which a reader checks
    /// separately, for any writer.
    pub fn writes_corrupt_binary_min_max(&self, physical_type: PhysicalType) -> bool {
        matches!(
            physical_type,
            PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY
        ) && self.corrupt_binary_min_max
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

/// The first version with PARQUET-251 fixed.
const PARQUET_251_FIXED: SemanticVersion<'static> = SemanticVersion::release(1, 8, 0);
/// The first version of Cloudera's backport of the PARQUET-251 fix.
const CDH_PARQUET_251_FIXED_START: SemanticVersion<'static> = SemanticVersion {
    pre: Some("cdh5.5.0"),
    ..SemanticVersion::release(1, 5, 0)
};
/// The version past the last one of Cloudera's backport.
const CDH_PARQUET_251_FIXED_END: SemanticVersion<'static> = SemanticVersion::release(1, 5, 0);

/// Whether parquet-java ignores the binary min and max of a file whose
/// `created_by` is `created_by` (`CorruptStatistics`).
fn parquet_java_ignores_binary_statistics(created_by: &str) -> bool {
    let Some((application, version)) = parse_like_parquet_java(created_by) else {
        return true;
    };
    if application != "parquet-mr" {
        return false;
    }
    let Some(v) = version.and_then(SemanticVersion::parse) else {
        return true;
    };
    let backport = v.compare(&CDH_PARQUET_251_FIXED_START).is_ge()
        && v.compare(&CDH_PARQUET_251_FIXED_END).is_lt();
    v.compare(&PARQUET_251_FIXED).is_lt() && !backport
}

/// A Java regex `\s`.
fn is_java_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r')
}

/// A character a Java regex `.` does not match.
fn is_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// The application and version (`None` if empty) of `created_by` as
/// parquet-java's `VersionParser` reads them, with its pattern
/// `(.*?)\s+version\s*(?:([^(]*?)\s*(?:\(\s*build\s*([^)]*?)\s*\))?)?`
/// matching all of `created_by`; `None` if it does not match or the
/// application is empty (both errors in parquet-java).
///
/// The application is the shortest prefix after which the rest matches, so
/// candidates are tried in order: each run of spaces followed by `version`.
/// The rest matches if it has no `(`, or if its first `(` starts a
/// `(build ...)` that ends `created_by`. Linear time: the first `(` after
/// a candidate only moves forward, and so does the `(build` check.
fn parse_like_parquet_java(created_by: &str) -> Option<(&str, Option<&str>)> {
    let len = created_by.len();
    // `(build ...)` from `open` to the end: a `build` after spaces, then no
    // `)` but the last character.
    let inner_close = created_by.strip_suffix(')').map(|before| before.rfind(')'));
    let ends_build = |open: usize| -> bool {
        let Some(inner_close) = inner_close else {
            return false;
        };
        open + 1 < len
            && inner_close.is_none_or(|close| close < open)
            && created_by[open + 1..]
                .trim_start_matches(is_java_space)
                .starts_with("build")
    };
    // The first `(` at or after a position, and whether it ends a build.
    let mut open: Option<Option<usize>> = None;
    let mut checked: Option<(usize, bool)> = None;
    let mut after_space = false;
    for (at, c) in created_by.char_indices() {
        let space = is_java_space(c);
        if space && !after_space {
            let rest = created_by[at..].trim_start_matches(is_java_space);
            if let Some(rest) = rest.strip_prefix("version") {
                let from = len - rest.len();
                let first_open = match open {
                    Some(Some(o)) if o >= from => Some(o),
                    Some(None) => None,
                    _ => created_by[from..].find('(').map(|o| from + o),
                };
                open = Some(first_open);
                let version = match first_open {
                    None => Some(rest),
                    Some(o) => {
                        let ok = match checked {
                            Some((c, ok)) if c == o => ok,
                            _ => ends_build(o),
                        };
                        checked = Some((o, ok));
                        ok.then(|| &created_by[from..o])
                    }
                };
                if let Some(version) = version {
                    let application = &created_by[..at];
                    if application.is_empty() {
                        return None;
                    }
                    let version = version.trim_matches(is_java_space);
                    return Some((application, Some(version).filter(|v| !v.is_empty())));
                }
            }
        }
        if is_line_terminator(c) {
            // In the application of every later candidate.
            return None;
        }
        after_space = space;
    }
    None
}

/// A version as parquet-java's `SemanticVersion` reads it:
/// `<major>.<minor>.<patch>[<unknown>][-<prerelease>][+<build>]`, numbers
/// up to `i32::MAX`.
#[derive(Debug, Clone, Copy)]
struct SemanticVersion<'a> {
    major: u32,
    minor: u32,
    patch: u32,
    /// Whether something other than a prerelease or a build follows the
    /// patch (`rc2` of `1.8.0rc2`): parquet-java's `prerelease` flag.
    unknown: bool,
    pre: Option<&'a str>,
}

impl<'a> SemanticVersion<'a> {
    const fn release(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
            unknown: false,
            pre: None,
        }
    }

    /// `v` if it matches
    /// `^(\d+)\.(\d+)\.(\d+)([^-+]*)?(?:-([^+]*))?(?:\+(.*))?$` and its
    /// numbers, those of the prerelease included, fit a Java `int`.
    fn parse(v: &'a str) -> Option<Self> {
        fn number(s: &str) -> Option<(u32, &str)> {
            let digits = s.bytes().take_while(u8::is_ascii_digit).count();
            let (number, rest) = s.split_at(digits);
            Some((java_int(number)?, rest))
        }
        let (major, rest) = number(v)?;
        let (minor, rest) = number(rest.strip_prefix('.')?)?;
        let (patch, rest) = number(rest.strip_prefix('.')?)?;
        let (unknown, rest) = rest.split_at(rest.find(['-', '+']).unwrap_or(rest.len()));
        let (pre, rest) = match rest.strip_prefix('-') {
            Some(pre) => {
                let (pre, rest) = pre.split_at(pre.find('+').unwrap_or(pre.len()));
                (Some(pre), rest)
            }
            None => (None, rest),
        };
        // The build is a `.*`, which does not match a line terminator.
        if !rest.is_empty() && rest.strip_prefix('+')?.contains(is_line_terminator) {
            return None;
        }
        if let Some(pre) = pre
            && identifiers(pre).any(|id| is_numeric(id) && java_int(id).is_none())
        {
            return None;
        }
        Some(Self {
            major,
            minor,
            patch,
            unknown: !unknown.is_empty(),
            pre,
        })
    }

    /// parquet-java's `SemanticVersion.compareTo`: by major, minor and
    /// patch, then a version with an unknown part before one without, then
    /// one with a prerelease before one without, then by prerelease.
    fn compare(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| other.unknown.cmp(&self.unknown))
            .then_with(|| match (self.pre, other.pre) {
                (Some(a), Some(b)) => compare_prereleases(a, b),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            })
    }
}

/// A non-empty run of ASCII digits that fits a Java `int`
/// (`Integer.parseInt`).
fn java_int(digits: &str) -> Option<u32> {
    let n: u32 = digits.parse().ok()?;
    (is_numeric(digits) && i32::try_from(n).is_ok()).then_some(n)
}

/// Whether `id` matches `\d+`.
fn is_numeric(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit())
}

/// The dot-separated identifiers of a prerelease, as Java's
/// `String.split("\\.")` returns them: trailing empty ones left out, and
/// the whole string if it has no dot.
fn identifiers(pre: &str) -> impl Iterator<Item = &str> {
    let ids = if pre.contains('.') {
        pre.trim_end_matches('.')
    } else {
        pre
    };
    let none = pre.contains('.') && ids.is_empty();
    ids.split('.').filter(move |_| !none)
}

/// parquet-java's `Prerelease.compareTo`: identifier by identifier, a
/// numeric one before a non-numeric one, numeric ones by value and others
/// by their UTF-16 code units; then the shorter list first.
fn compare_prereleases(a: &str, b: &str) -> Ordering {
    let mut a_ids = identifiers(a);
    let mut b_ids = identifiers(b);
    loop {
        let (x, y) = match (a_ids.next(), b_ids.next()) {
            (Some(x), Some(y)) => (x, y),
            (x, y) => return x.is_some().cmp(&y.is_some()),
        };
        let order = match (is_numeric(x), is_numeric(y)) {
            (true, true) => java_int(x).cmp(&java_int(y)),
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => x.encode_utf16().cmp(y.encode_utf16()),
        };
        if order.is_ne() {
            return order;
        }
    }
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

    #[test]
    fn version_text_keeps_the_prerelease() {
        for (created_by, text, prerelease) in [
            (
                "parquet-mr version 1.5.0-cdh5.5.0 (build abcd)",
                Some("1.5.0-cdh5.5.0"),
                Some("cdh5.5.0"),
            ),
            (
                "parquet-mr version 1.8.0rc2-SNAPSHOT (build ddb469a)",
                Some("1.8.0rc2-SNAPSHOT"),
                Some("SNAPSHOT"),
            ),
            (
                "parquet-mr version 1.5.0ab-cdh5.5.0+cd (build abcd)",
                Some("1.5.0ab-cdh5.5.0+cd"),
                Some("cdh5.5.0"),
            ),
            (
                "impala version 1.3.0-INTERNAL (build 8a48ddb)",
                Some("1.3.0-INTERNAL"),
                Some("INTERNAL"),
            ),
            ("parquet-mr version 1.8.0", Some("1.8.0"), None),
            ("parquet-mr version 1.8.0+abc", Some("1.8.0+abc"), None),
            ("parquet-mr version 1.6.22rc99", Some("1.6.22rc99"), None),
            ("parquet-mr version 1.5.0-", Some("1.5.0-"), Some("")),
            ("parquet-mr version 1.7", Some("1.7"), None),
            ("parquet-mr version 1-SNAPSHOT", Some("1-SNAPSHOT"), None),
            (
                "parquet-mr version 1.8.0-99999999999",
                Some("1.8.0-99999999999"),
                None,
            ),
            ("  parquet-mr   version   1.2.8  ", Some("1.2.8"), None),
            ("parquet-mr version ", None, None),
            ("parquet-mr version  (build abcd)", None, None),
            ("parquet-mr version (build abcd)", None, None),
            ("parquet-mr", None, None),
            ("", None, None),
        ] {
            let v = WriterVersion::parse(created_by);
            assert_eq!(
                (v.version_text(), v.prerelease()),
                (text, prerelease),
                "{created_by:?}"
            );
        }
        assert_eq!(WriterVersion::of(None).version_text(), None);

        // The prerelease tells versions apart, not their order by number.
        let snapshot = WriterVersion::parse("parquet-mr version 1.8.0-SNAPSHOT");
        let release = WriterVersion::parse("parquet-mr version 1.8.0");
        assert_ne!(snapshot, release);
        assert_eq!(snapshot.version(), release.version());
        assert!(!snapshot.is_before("parquet-mr", (1, 8, 0)));
        assert!(snapshot.is_before("parquet-mr", (1, 8, 1)));
    }

    #[test]
    fn semantic_versions_order_as_in_parquet_java() {
        let ascending = [
            "1.4.10",
            "1.5.0ab-cdh5.5.0",
            "1.5.0-cdh5.4.9",
            "1.5.0-cdh5.4.999",
            "1.5.0-cdh5.5.0",
            "1.5.0-cdh5.5.1",
            // A non-numeric identifier sorts after a numeric one.
            "1.5.0-cdh5.5.0-SNAPSHOT",
            "1.5.0-cdh5.6.0",
            "1.5.0",
            "1.7.999",
            "1.8.0rc2-SNAPSHOT",
            "1.8.0rc2",
            "1.8.0-SNAPSHOT",
            "1.8.0",
            "1.8.1",
            "1.10.0-alpha",
            "1.10.0-alpha.1",
            "1.10.0-alpha.beta",
            "1.10.0-beta",
            "1.10.0-beta.2",
            "1.10.0-beta.11",
            "1.10.0-rc.1",
            "1.10.0",
            "2.0.0",
        ];
        let parsed: Vec<_> = ascending
            .iter()
            .map(|v| SemanticVersion::parse(v).unwrap())
            .collect();
        for (i, a) in parsed.iter().enumerate() {
            for (j, b) in parsed.iter().enumerate() {
                assert_eq!(
                    a.compare(b),
                    i.cmp(&j),
                    "{} vs {}",
                    ascending[i],
                    ascending[j]
                );
            }
        }
        // Build metadata does not order; trailing empty identifiers do not
        // count, as Java's `split` drops them.
        let equal = |a, b| {
            let (a, b) = (SemanticVersion::parse(a), SemanticVersion::parse(b));
            a.unwrap().compare(&b.unwrap())
        };
        assert_eq!(equal("1.8.0+a", "1.8.0+b"), Ordering::Equal);
        assert_eq!(equal("1.8.0-a..", "1.8.0-a"), Ordering::Equal);
        assert_eq!(equal("1.8.0-..", "1.8.0-a"), Ordering::Less);
        assert_eq!(equal("1.8.0-", "1.8.0-0"), Ordering::Greater);

        for not_semantic in [
            "1.8",
            "1",
            "1.8.x",
            ".1.8.0",
            "1..8.0",
            "2147483648.0.0",
            "1.8.0-2147483648",
            "1.8.0+a\nb",
            "",
        ] {
            assert!(
                SemanticVersion::parse(not_semantic).is_none(),
                "{not_semantic:?}"
            );
        }
        assert!(SemanticVersion::parse("2147483647.0.0-2147483647+x").is_some());
        assert!(SemanticVersion::parse("1.8.0-a\nb").is_some());
    }

    #[test]
    fn created_by_parses_as_parquet_java_parses_it() {
        for (created_by, parsed) in [
            (
                "parquet-mr version 1.6.0",
                Some(("parquet-mr", Some("1.6.0"))),
            ),
            (
                "parquet-mr version 1.8.0rc2-SNAPSHOT (build ddb469a)",
                Some(("parquet-mr", Some("1.8.0rc2-SNAPSHOT"))),
            ),
            (
                "parquet-mr version 1.6.0 ( build  abcd )",
                Some(("parquet-mr", Some("1.6.0"))),
            ),
            (
                "parquet-mr version 1.6.0(build)",
                Some(("parquet-mr", Some("1.6.0"))),
            ),
            (
                "parquet-mr version (build abcd)",
                Some(("parquet-mr", None)),
            ),
            ("parquet-mr version", Some(("parquet-mr", None))),
            (
                "parquet-mr version1.8.0",
                Some(("parquet-mr", Some("1.8.0"))),
            ),
            (
                "parquet-mr\tversion\t1.8.0",
                Some(("parquet-mr", Some("1.8.0"))),
            ),
            (
                "a version b version 1.2.3",
                Some(("a", Some("b version 1.2.3"))),
            ),
            (
                "a version (x) version 1.2.3",
                Some(("a version (x)", Some("1.2.3"))),
            ),
            (
                "  parquet-mr   version   1.2.8  ",
                Some(("  parquet-mr", Some("1.2.8"))),
            ),
            ("app\n version 1.8.0", Some(("app", Some("1.8.0")))),
            ("parquet-mr version 1.8.0 (build", None),
            ("parquet-mr version 1.8.0 (build a) b", None),
            ("parquet-mr version 1.8.0 (build a)) ", None),
            ("parquet-mr version 1.8.0 (abc)", None),
            ("x\nparquet-mr version 1.8.0", None),
            (" version 1.8.0", None),
            ("version 1.8.0", None),
            ("parquet-mr", None),
            ("unknown", None),
            ("", None),
        ] {
            assert_eq!(
                parse_like_parquet_java(created_by),
                parsed,
                "{created_by:?}"
            );
        }
        // Linear in the length of hostile strings.
        let long = "a version (build x".repeat(20_000);
        assert_eq!(parse_like_parquet_java(&long), None);
        let long = format!("{}(build x", "a version ".repeat(20_000));
        assert_eq!(parse_like_parquet_java(&long), None);
    }

    #[test]
    fn writers_with_corrupt_binary_statistics() {
        for (created_by, corrupt) in [
            // PARQUET-251, with Cloudera's backport.
            (Some("parquet-mr version 1.5.0-cdh5.4.9"), true),
            (
                Some("parquet-mr version 1.5.0-cdh5.4.999 (build abcd)"),
                true,
            ),
            (Some("parquet-mr version 1.5.0-cdh5.5.0"), false),
            (
                Some("parquet-mr version 1.5.0-cdh5.5.0 (build abcd)"),
                false,
            ),
            (
                Some(
                    "parquet-mr version 1.5.0-cdh5.5.0-SNAPSHOT \
                     (build 956ed6c14c611b4c4eaaa1d6e5b9a9c6d4dfa336)",
                ),
                false,
            ),
            (
                Some("parquet-mr version 1.5.0-cdh5.5.1 (build abcd)"),
                false,
            ),
            (Some("parquet-mr version 1.5.0-cdh5.6.0"), false),
            (
                Some("parquet-mr version 1.5.0ab-cdh5.5.0+cd (build abcd)"),
                true,
            ),
            (Some("parquet-mr version 1.4.10 (build abcd)"), true),
            (Some("parquet-mr version 1.5.0"), true),
            (Some("parquet-mr version 1.5.1 (build abcd)"), true),
            (Some("parquet-mr version 1.6.0 (build abcd)"), true),
            (
                Some("parquet-mr version 1.6.0t-01-abcdefg (build abcd)"),
                true,
            ),
            (
                Some("parquet-mr version 1.6.22rc99-SNAPSHOT (build abcd)"),
                true,
            ),
            (Some("parquet-mr version 1.7.9"), true),
            (Some("parquet-mr version 1.7.999 (build abcd)"), true),
            (Some("parquet-mr version 1.8.0-SNAPSHOT"), true),
            (
                Some("parquet-mr version 1.8.0rc2-SNAPSHOT (build abcd)"),
                true,
            ),
            (Some("parquet-mr version 1.8.0rc2"), true),
            (Some("parquet-mr version 1.8.0"), false),
            (Some("parquet-mr version 1.8.0 (build abcd)"), false),
            (Some("parquet-mr version 1.8.0+abc"), false),
            (
                Some("parquet-mr version 1.8.1rc3-SNAPSHOT (build abcd)"),
                false,
            ),
            (Some("parquet-mr version 1.8.1rc3 (build abcd)"), false),
            (
                Some("parquet-mr version 1.9.0t-01-abcdefg (build abcd)"),
                false,
            ),
            (Some("parquet-mr version 1.10.1 (build a89df8f)"), false),
            (Some("parquet-mr version 2.0.0"), false),
            (Some("parquet-mr version1.8.0"), false),
            // PARQUET-297 and created_by that does not parse.
            (None, true),
            (Some(""), true),
            (Some("unknown"), true),
            (Some("unparsable string"), true),
            (Some("parquet-mr"), true),
            (Some("parquet-mr version"), true),
            (Some("parquet-mr version (build abcd)"), true),
            (Some("parquet-mr version  (build abcd)"), true),
            (Some("parquet-mr version (build)"), true),
            (Some("parquet-mr version 1.6.0 (build )"), true),
            (Some("parquet-mr version 1.8.0 (build"), true),
            (Some("parquet-mr version 1.8.0 (build abcd) x"), true),
            (Some("parquet-mr version 1.8"), true),
            (Some("parquet-mr version 2"), true),
            (Some("parquet-mr version x1.8.0"), true),
            (Some("parquet-mr version 99999999999.1.2"), true),
            (Some("parquet-mr version 1.8.0-99999999999"), true),
            (Some("parquet-mr version 1.8.0+a\nb"), true),
            (Some(" version 1.8.0"), true),
            (Some("x\nparquet-mr version 1.8.0"), true),
            (Some("parquet-cpp"), true),
            // Other writers.
            (Some("  parquet-mr version 1.6.0"), false),
            (Some("parquet-cpp version 1.0.0"), false),
            (Some("parquet-cpp version 1.5.1-SNAPSHOT"), false),
            (Some("parquet-cpp-arrow version 14.0.2"), false),
            (Some("parquet-rs version 53.0.0"), false),
            (Some("impala version 1.6.0 (build )"), false),
            (Some("impala version (build abcd)"), false),
            (Some("impala version (build)"), false),
            (Some("imapla version 1.6.0 (build abcd)"), false),
        ] {
            let v = WriterVersion::of(created_by);
            for t in [PhysicalType::BYTE_ARRAY, PhysicalType::FIXED_LEN_BYTE_ARRAY] {
                assert_eq!(
                    v.writes_corrupt_binary_min_max(t),
                    corrupt,
                    "{created_by:?} {t:?}"
                );
            }
            for t in [
                PhysicalType::BOOLEAN,
                PhysicalType::INT32,
                PhysicalType::INT64,
                PhysicalType::INT96,
                PhysicalType::FLOAT,
                PhysicalType::DOUBLE,
            ] {
                assert!(!v.writes_corrupt_binary_min_max(t), "{created_by:?} {t:?}");
            }
        }
    }
}
