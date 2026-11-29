//! A dictionary of a column chunk with the keys of the page being filled,
//! and when the chunk uses it, shared by every dictionary-encoded kind.
//!
//! Values are interned as they arrive, so that the dictionary's size and
//! cardinality can be checked while the chunk is written. The checks run at
//! fixed row counts and PLAIN byte counts of the chunk, and pages end where
//! the next value would not fit, so the output does not depend on how the
//! rows are split into batches.

use par1_format::errors::Result;
use par1_format::schema::{ColumnDescriptor, ColumnPath};
use par1_format::types::{Encoding, Type as PhysicalType};

use super::encoding::fallback_encoding;
use super::values::{Decision, Step, page_row_limit};
use crate::properties::WriterProperties;
use par1_kernel::dict::{Bits, ByteDictionary, FixedDictionary};
use par1_kernel::rle;

/// The dictionary is checked every this many rows of the chunk.
const CHECK_ROWS: usize = 4096;

/// PLAIN-encoded bytes between checks of the dictionary, at most. Bounds how
/// far the dictionary page can grow past its limit before falling back.
const MAX_CHECK_BYTES: usize = 256 * 1024;

/// Stage 1 early-abandon row count: abandons obviously high-cardinality chunks
/// at 4K rows before interning 16K rows.
const EARLY_ABANDON_CHECK_ROWS: usize = CHECK_ROWS;

/// Stage 2 abandon row count: final cardinality and cost-benefit check before
/// the first page of default size (20,000 rows) completes, whatever the null
/// density; a multiple of [`CHECK_ROWS`].
const ABANDON_CHECK_ROWS: usize = 16 * 1024;

/// Minimum non-null values required before the 4K early check may abandon, so
/// sparse-null columns wait for the larger 16K sample.
const MIN_EARLY_CHECK_VALUES: u64 = 1024;

/// Minimum non-null values required before the 16K check may abandon.
const MIN_CHECK_VALUES: u64 = 256;

/// Below this distinct / interned ratio (at least 4x repetition on average),
/// the dictionary is never abandoned by the cost-benefit check.
const MIN_ABANDON_DISTINCT_RATIO: f64 = 0.25;

/// Maximum fraction of `entry_bytes` that dictionary keys alone may consume
/// asymptotically before the dictionary is considered uneconomical.
const MAX_KEY_BYTE_FRACTION: f64 = 0.75;

/// How early dictionary abandonment adapts to the column's fallback encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AbandonPolicy {
    /// Fallback is `PLAIN` (or `BYTE_STREAM_SPLIT` / `DELTA_LENGTH_BYTE_ARRAY`):
    /// standard `entry_bytes`-based cost-benefit model against PLAIN.
    Standard,
    /// Fallback is `DELTA_BINARY_PACKED` (Parquet V2 default or explicit for
    /// `INT32` / `INT64`): delta encoding is compact and fast, so marginal
    /// dictionaries are abandoned more readily.
    DeltaBinaryPacked,
    /// Fallback is `DELTA_BYTE_ARRAY` (Parquet V2 default or explicit for
    /// `BYTE_ARRAY` / untyped `FIXED_LEN_BYTE_ARRAY`, or explicitly configured):
    /// prefix-delta encoding is slower and less effective on unsorted random
    /// values, so dictionaries are kept more conservatively.
    DeltaByteArray,
    /// Parquet V2 default `DELTA_BYTE_ARRAY` on a `FIXED_LEN_BYTE_ARRAY` column
    /// with a logical or converted type (e.g. Decimal, Float16, Interval, UUID):
    /// skip ratio-based early abandonment and only fall back when the dictionary
    /// reaches `dictionary_page_size_limit`, preserving compatibility with
    /// readers (such as DuckDB 1.4.1) that reject `DELTA_BYTE_ARRAY` on typed
    /// fixed-length columns.
    LimitOnly,
}

impl AbandonPolicy {
    pub(crate) fn of(descr: &ColumnDescriptor, props: &WriterProperties) -> Self {
        let fallback = fallback_encoding(descr, props);
        let explicit = props.encoding(descr.path()).is_some();

        match fallback {
            Encoding::DELTA_BINARY_PACKED => Self::DeltaBinaryPacked,
            Encoding::DELTA_BYTE_ARRAY => {
                let typed_flba = descr.physical_type() == PhysicalType::FIXED_LEN_BYTE_ARRAY
                    && (descr.logical_type().is_some() || descr.converted_type().is_some());
                if !explicit && typed_flba {
                    Self::LimitOnly
                } else {
                    Self::DeltaByteArray
                }
            }
            _ => Self::Standard,
        }
    }

    /// Maximum `(dict_bytes + key_bytes) / plain_bytes` ratio considered
    /// promising before abandoning.
    fn max_cost_ratio(self) -> f64 {
        match self {
            Self::Standard => 0.95,
            Self::DeltaBinaryPacked => 0.85,
            Self::DeltaByteArray => 1.00,
            Self::LimitOnly => f64::INFINITY,
        }
    }

    /// Minimum `distinct / interned` ratio required for Stage 1 (4K) early
    /// abandonment.
    fn early_distinct_ratio(self) -> f64 {
        match self {
            Self::Standard => 0.90,
            Self::DeltaBinaryPacked => 0.85,
            Self::DeltaByteArray => 0.95,
            Self::LimitOnly => f64::INFINITY,
        }
    }
}

/// The interners of the value kinds.
pub(crate) trait Interner {
    /// Number of distinct values.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Bits needed for the largest key.
    fn bit_width(&self) -> u8 {
        rle::key_bit_width(self.len())
    }
    /// The PLAIN-encoded dictionary page.
    fn page_bytes(&self) -> &[u8];
    /// The longest probe of a lookup so far, large for colliding input.
    fn max_probe_len(&self) -> usize;
    fn clear(&mut self);
    /// Makes room for `additional` more distinct values.
    fn reserve(&mut self, additional: usize);
    /// Whether a chunk is worth presizing for the distinct values of the
    /// previous one.
    fn presize(&self) -> bool {
        true
    }
}

impl Interner for ByteDictionary {
    fn len(&self) -> usize {
        self.len()
    }
    fn is_empty(&self) -> bool {
        self.is_empty()
    }
    fn page_bytes(&self) -> &[u8] {
        self.page_bytes()
    }
    fn max_probe_len(&self) -> usize {
        self.max_probe_len()
    }
    fn clear(&mut self) {
        self.clear();
    }
    fn reserve(&mut self, additional: usize) {
        self.reserve(additional);
    }
}

impl<K: Bits> Interner for FixedDictionary<K> {
    fn len(&self) -> usize {
        self.len()
    }
    fn is_empty(&self) -> bool {
        self.is_empty()
    }
    fn page_bytes(&self) -> &[u8] {
        self.page_bytes()
    }
    fn max_probe_len(&self) -> usize {
        self.max_probe_len()
    }
    fn clear(&mut self) {
        self.clear();
    }
    fn reserve(&mut self, additional: usize) {
        self.reserve(additional);
    }
    /// A direct table is sized by the value range, not the count.
    fn presize(&self) -> bool {
        self.is_hashed()
    }
}

/// Bounds of one planning step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) rows: usize,
    pub(crate) values: usize,
    /// PLAIN-encoded bytes of the step's values.
    pub(crate) bytes: usize,
    /// Admit one value even if it alone exceeds `bytes`.
    pub(crate) force_first: bool,
}

impl Limits {
    /// No limits on `rows` rows.
    pub(crate) fn none(rows: usize) -> Self {
        Self {
            rows,
            values: usize::MAX,
            bytes: usize::MAX,
            force_first: true,
        }
    }
}

/// The dictionary of a column chunk, the keys of the open
/// dictionary-encoded page, and when the chunk uses them.
#[derive(Debug)]
pub(crate) struct Dictionary<D> {
    /// The distinct values.
    pub(crate) values: D,
    enabled: bool,
    dictionary_limit: usize,
    check_bytes: usize,
    /// The data page size and row count limits.
    data_page_bytes: usize,
    page_rows: usize,
    /// Probe length that signals colliding input, abandoning the dictionary.
    max_probe_len: usize,
    /// Early-abandonment policy adapted to the column's fallback encoding.
    policy: AbandonPolicy,
    /// Whether values are written in the fallback encoding (see
    /// [`fallback_encoding`](super::encoding::fallback_encoding)) for the
    /// rest of the chunk.
    plain: bool,
    /// Keys of the open page's values.
    pub(crate) keys: Vec<u32>,
    /// Most values the open page may hold.
    page_value_cap: usize,
    /// Rows and values of the chunk so far, while it uses the dictionary.
    chunk_rows: usize,
    /// The chunk row at which the next check is due, a multiple of
    /// [`CHECK_ROWS`]. Forced steps can take rows past it.
    next_check: usize,
    chunk_values: u64,
    bytes_since_check: usize,
    early_checked: bool,
    ratio_checked: bool,
    abandoned: bool,
    pages: usize,
    dictionary_pages: usize,
}

impl<D: Interner> Dictionary<D> {
    pub(crate) fn new(
        values: D,
        props: &WriterProperties,
        path: &ColumnPath,
        max_probe_len: usize,
        policy: AbandonPolicy,
    ) -> Self {
        let enabled = props.dictionary_enabled(path);
        let dictionary_limit = props.column_dictionary_page_size_limit(path);

        Self {
            values,
            enabled,
            dictionary_limit,
            check_bytes: dictionary_limit.clamp(1, MAX_CHECK_BYTES),
            data_page_bytes: props.column_data_page_size_limit(path),
            page_rows: page_row_limit(props, path),
            max_probe_len,
            policy,
            plain: !enabled,
            keys: Vec::new(),
            page_value_cap: 0,
            chunk_rows: 0,
            next_check: CHECK_ROWS,
            chunk_values: 0,
            bytes_since_check: 0,
            early_checked: false,
            ratio_checked: false,
            abandoned: false,
            pages: 0,
            dictionary_pages: 0,
        }
    }

    pub(crate) fn is_fallback(&self) -> bool {
        self.plain
    }

    /// The most rows of a dictionary-encoded page.
    pub(crate) fn page_rows(&self) -> usize {
        self.page_rows
    }

    /// The most values of the open dictionary-encoded page, as of the last
    /// [`Self::limits`].
    pub(crate) fn page_value_cap(&self) -> usize {
        self.page_value_cap
    }

    /// Limits of the next step of at most `rows` rows while the dictionary
    /// is used; none if `force`.
    pub(crate) fn limits(&mut self, rows: usize, force: bool) -> Limits {
        debug_assert!(!self.plain);

        if self.keys.is_empty() {
            let distinct = self.values.len();
            self.page_value_cap = key_page_cap(distinct, self.data_page_bytes, self.page_rows);
        }

        if force {
            return Limits::none(rows);
        }

        Limits {
            rows: rows.min(self.next_check.saturating_sub(self.chunk_rows)),
            values: self.page_value_cap.saturating_sub(self.keys.len()),
            bytes: self.check_bytes.saturating_sub(self.bytes_since_check),
            force_first: self.bytes_since_check == 0,
        }
    }

    /// What to do when a step within [`Self::limits`] took no rows.
    pub(crate) fn blocked(&self) -> Step {
        if self.keys.len() >= self.page_value_cap {
            Step::FlushPage
        } else {
            Step::Check
        }
    }

    /// Records a step of `rows` rows holding `values` values of `bytes`
    /// PLAIN-encoded bytes, whose keys were appended to [`Self::keys`].
    pub(crate) fn took(&mut self, rows: usize, values: usize, bytes: usize) {
        self.chunk_rows += rows;
        self.chunk_values += values as u64;
        self.bytes_since_check += bytes;
    }

    /// Whether [`Self::check`] is due after a step that took rows.
    pub(crate) fn check_due(&self) -> bool {
        !self.plain && self.chunk_rows >= self.next_check
    }

    /// Decides whether to keep the dictionary. It is abandoned if it does
    /// not pay off, and the chunk falls back to the fallback encoding once
    /// the dictionary page reaches its limit.
    pub(crate) fn check(&mut self) -> Decision {
        self.bytes_since_check = 0;
        self.next_check = (self.chunk_rows / CHECK_ROWS + 1) * CHECK_ROWS;

        if self.plain {
            return Decision::Keep;
        }

        let page_bytes = self.values.page_bytes().len();
        let mut abandon = self.values.max_probe_len() > self.max_probe_len;

        if !abandon && self.policy != AbandonPolicy::LimitOnly {
            if !self.ratio_checked && self.chunk_rows >= ABANDON_CHECK_ROWS {
                self.early_checked = true;
                self.ratio_checked = true;
                if self.chunk_values >= MIN_CHECK_VALUES {
                    abandon = self.unpromising_at(
                        self.values.len(),
                        page_bytes,
                        MIN_ABANDON_DISTINCT_RATIO,
                    );
                }
            } else if !self.early_checked && self.chunk_rows >= EARLY_ABANDON_CHECK_ROWS {
                self.early_checked = true;
                if self.pages == 0 && self.chunk_values >= MIN_EARLY_CHECK_VALUES {
                    abandon = self.unpromising_at(
                        self.values.len(),
                        page_bytes,
                        self.policy.early_distinct_ratio(),
                    );
                }
            }
        }

        if abandon {
            self.abandoned = true;

            if self.pages == 0 {
                Decision::Restart
            } else {
                Decision::Fallback
            }
        } else if page_bytes >= self.dictionary_limit {
            Decision::Fallback
        } else {
            Decision::Keep
        }
    }

    /// Whether the dictionary does not pay off given `distinct` entries of
    /// `page_bytes` PLAIN bytes across `self.chunk_values` values, requiring
    /// `distinct / chunk_values > min_distinct_ratio` before abandoning.
    ///
    /// Two conditions must both hold to abandon:
    /// 1. Cost-benefit (`entry_bytes` model): the observed byte ratio of
    ///    `RLE_DICTIONARY` to `PLAIN`,
    ///    `(page_bytes + n * key_bytes) / (n * entry_bytes) = d / n + key_bytes / entry_bytes`,
    ///    exceeds `self.policy.max_cost_ratio()`.
    /// 2. Capacity (coupon-collector bound): more distinct values than fit
    ///    economically within `self.dictionary_limit` are needed to explain `d`
    ///    distinct values in `n` draws, since `n` values drawn uniformly from
    ///    `c` distinct ones hold `c * (1 - e^(-n / c))` distinct values on
    ///    average. A column of 65,536 distinct 8-byte values has 88% distinct
    ///    values in its first 16K, yet its dictionary fits the default page
    ///    limit and makes the chunk several times smaller than PLAIN.
    fn unpromising_at(&self, distinct: usize, page_bytes: usize, min_distinct_ratio: f64) -> bool {
        if distinct == 0 || page_bytes == 0 {
            return false;
        }

        let n = self.chunk_values as f64;
        let d = distinct as f64;

        if d <= min_distinct_ratio * n {
            return false;
        }

        let entry_bytes = page_bytes as f64 / d;
        let key_bytes = f64::from(rle::key_bit_width(distinct)) / 8.0;
        let cost_ratio = d / n + key_bytes / entry_bytes;

        if cost_ratio <= self.policy.max_cost_ratio() {
            return false;
        }

        let c = self.effective_capacity(entry_bytes);
        if c <= 0.0 {
            return true;
        }

        -c * (-n / c).exp_m1() < d
    }

    /// Maximum distinct values that both fit `self.dictionary_limit` and keep
    /// dictionary keys below [`MAX_KEY_BYTE_FRACTION`] of `entry_bytes`.
    fn effective_capacity(&self, entry_bytes: f64) -> f64 {
        let by_limit = self.dictionary_limit as f64 / entry_bytes;
        let max_key_bits = (entry_bytes * 8.0 * MAX_KEY_BYTE_FRACTION).floor();

        if max_key_bits < 24.0 {
            let by_keys = 2.0_f64.powf(max_key_bits.max(0.0));
            by_limit.min(by_keys)
        } else {
            by_limit
        }
    }

    /// Writes the rest of the chunk in the fallback encoding. The page must
    /// be empty.
    pub(crate) fn switch_to_fallback(&mut self) {
        debug_assert!(self.keys.is_empty());
        self.plain = true;
    }

    /// Drops the dictionary and the open page's keys before any page was
    /// written, so that the chunk can be written in the fallback encoding
    /// from the start.
    pub(crate) fn discard(&mut self) {
        debug_assert_eq!(self.pages, 0);
        self.keys.clear();
        self.values.clear();
        self.plain = true;
    }

    /// Upper bound of the bytes [`Self::encode_keys`] writes for the open
    /// page.
    pub(crate) fn keys_bound(&self) -> usize {
        1 + rle::max_encoded_len(self.keys.len(), self.values.bit_width())
    }

    /// Records a page in the fallback encoding.
    pub(crate) fn fallback_page_written(&mut self) {
        self.pages += 1;
    }

    /// Encodes the open page's keys to `out`, as the body of an
    /// `RLE_DICTIONARY` page.
    pub(crate) fn encode_keys(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let bit_width = self.values.bit_width();
        self.pages += 1;
        self.dictionary_pages += 1;
        out.reserve(self.keys_bound());
        out.push(bit_width);
        let result = rle::encode_hybrid(&self.keys, bit_width, out);
        self.keys.clear();
        result
    }

    /// Whether the chunk has dictionary-encoded pages, and so a dictionary
    /// page.
    pub(crate) fn has_dictionary_pages(&self) -> bool {
        self.dictionary_pages > 0
    }

    /// The PLAIN-encoded dictionary page and its number of values, if the
    /// chunk has dictionary-encoded pages.
    pub(crate) fn dictionary_page(&self) -> Option<(&[u8], usize)> {
        self.has_dictionary_pages()
            .then(|| (self.values.page_bytes(), self.values.len()))
    }

    /// Bytes of the dictionary page so far.
    pub(crate) fn page_len(&self) -> usize {
        self.values.page_bytes().len()
    }

    /// Resets the chunk state for the next row group independently of previous
    /// chunks (per-row-group stateless), presizing the dictionary buffers if
    /// this chunk kept its dictionary.
    pub(crate) fn reset(&mut self) {
        let kept = !self.abandoned;
        let distinct = self.values.len();
        let presize = kept && !self.values.is_empty() && self.values.presize();
        self.values.clear();

        if presize {
            self.values.reserve(distinct);
        }

        self.keys.clear();
        self.chunk_rows = 0;
        self.next_check = CHECK_ROWS;
        self.chunk_values = 0;
        self.bytes_since_check = 0;
        self.early_checked = false;
        self.ratio_checked = false;
        self.abandoned = false;
        self.pages = 0;
        self.dictionary_pages = 0;
        self.plain = !self.enabled;
    }
}

/// The most values a dictionary page started when the dictionary holds
/// `known` values can hold within `page_bytes`, assuming every one of them
/// is a new key, and at most `max`.
fn key_page_cap(known: usize, page_bytes: usize, max: usize) -> usize {
    // One byte holds the bit width
    let fits = |n: usize| rle::max_encoded_len(n, rle::key_bit_width(known + n)) < page_bytes;

    if fits(max) {
        return max;
    }

    if !fits(1) {
        return 1;
    }

    // fits(lo) && !fits(hi)
    let (mut lo, mut hi) = (1, max);

    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;

        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    lo
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use par1_format::schema::PrimitiveType;
    use par1_format::types::{ConvertedType, DecimalType, LogicalType, Repetition};

    use crate::properties::WriterVersion;

    #[derive(Debug, Default)]
    struct MockInterner {
        distinct: usize,
        page: Vec<u8>,
        max_probe: usize,
    }

    impl MockInterner {
        fn set(&mut self, distinct: usize, entry_bytes: usize) {
            self.distinct = distinct;
            self.page.resize(distinct * entry_bytes, 0);
        }
    }

    impl Interner for MockInterner {
        fn len(&self) -> usize {
            self.distinct
        }
        fn page_bytes(&self) -> &[u8] {
            &self.page
        }
        fn max_probe_len(&self) -> usize {
            self.max_probe
        }
        fn clear(&mut self) {
            self.distinct = 0;
            self.page.clear();
            self.max_probe = 0;
        }
        fn reserve(&mut self, _additional: usize) {}
    }

    fn dict_with(props: &WriterProperties, policy: AbandonPolicy) -> Dictionary<MockInterner> {
        Dictionary::new(
            MockInterner::default(),
            props,
            &ColumnPath::from("c"),
            32,
            policy,
        )
    }

    fn col_descr(
        physical: PhysicalType,
        length: Option<i32>,
        logical: Option<LogicalType>,
        converted: Option<ConvertedType>,
    ) -> ColumnDescriptor {
        let is_decimal = matches!(converted, Some(ConvertedType::DECIMAL))
            || matches!(logical, Some(LogicalType::Decimal(_)));
        let mut b = PrimitiveType::builder("c", physical)
            .with_repetition(Repetition::OPTIONAL)
            .with_length(length)
            .with_converted_type(converted)
            .with_logical_type(logical);
        if is_decimal {
            b = b.with_precision(30).with_scale(2);
        }
        let leaf = Arc::new(b.build().unwrap());
        ColumnDescriptor::new(leaf, 1, 0, ColumnPath::from("c"))
    }

    #[test]
    fn key_page_cap_fits_the_page() {
        for (known, page_bytes, max) in [(0, 1 << 20, 20_000), (100, 1000, 20_000), (0, 1, 5)] {
            let cap = key_page_cap(known, page_bytes, max);
            assert!(cap >= 1 && cap <= max);

            if cap > 1 {
                assert!(rle::max_encoded_len(cap, rle::key_bit_width(known + cap)) < page_bytes);
            }

            if cap < max {
                let more = cap + 1;
                assert!(rle::max_encoded_len(more, rle::key_bit_width(known + more)) >= page_bytes);
            }
        }
    }

    #[test]
    fn per_rg_stateless_reset() {
        let props = WriterProperties::default();
        let mut d = dict_with(&props, AbandonPolicy::Standard);

        // RG 0: unique 8-byte values abandon at 4K via Restart
        d.values.set(4096, 8);
        d.took(4096, 4096, 4096 * 8);
        assert_eq!(d.check(), Decision::Restart);
        d.discard();
        assert!(d.is_fallback());

        // RG 1 starts fresh in dictionary mode (no sticky PLAIN state)
        d.reset();
        assert!(!d.is_fallback());
        d.values.set(50, 8);
        d.took(16_384, 16_384, 16_384 * 8);
        assert_eq!(d.check(), Decision::Keep);
        assert!(!d.is_fallback());

        // Disabled dictionaries remain in fallback mode across resets
        let disabled = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .build();
        let mut d_off = dict_with(&disabled, AbandonPolicy::Standard);
        assert!(d_off.is_fallback());
        d_off.reset();
        assert!(d_off.is_fallback());
    }

    #[test]
    fn two_stage_4k_early_restart_and_16k_decision() {
        let props = WriterProperties::default();

        // 1. Unique values trigger Stage 1 (4K) early Restart
        let mut d = dict_with(&props, AbandonPolicy::Standard);
        d.values.set(4096, 8);
        d.took(4096, 4096, 4096 * 8);
        assert_eq!(d.check(), Decision::Restart);

        // 2. 65,536 distinct 8-byte values survive both 4K and 16K
        let mut d = dict_with(&props, AbandonPolicy::Standard);
        d.values.set(3971, 8); // 65536 * (1 - exp(-4096/65536))
        d.took(4096, 4096, 4096 * 8);
        assert_eq!(d.check(), Decision::Keep);
        d.values.set(14_496, 8); // 65536 * (1 - exp(-16384/65536))
        d.took(12_288, 12_288, 12_288 * 8);
        assert_eq!(d.check(), Decision::Keep);

        // 3. Sparse-null column (< MIN_EARLY_CHECK_VALUES at 4K) waits for 16K
        let mut d = dict_with(&props, AbandonPolicy::Standard);
        d.values.set(400, 8);
        d.took(4096, 400, 400 * 8);
        assert_eq!(d.check(), Decision::Keep);
        d.values.set(1600, 8);
        d.took(12_288, 1200, 1200 * 8);
        assert_eq!(d.check(), Decision::Restart);

        // 4. Tiny data pages (pages > 0 at 4K) skip 4K early abandon to avoid
        //    splitting a page mid-stream, then fall back at 16K
        let mut d = dict_with(&props, AbandonPolicy::Standard);
        d.encode_keys(&mut Vec::new()).unwrap(); // pages == 1
        d.values.set(4096, 8);
        d.took(4096, 4096, 4096 * 8);
        assert_eq!(d.check(), Decision::Keep);
        d.values.set(16_384, 8);
        d.took(12_288, 12_288, 12_288 * 8);
        assert_eq!(d.check(), Decision::Fallback);

        // 5. Moderately high distinctness (below 4K 90% floor) survives 4K,
        //    then abandons at 16K when cost & capacity both fail
        let small_limit = WriterProperties::builder()
            .set_dictionary_page_size_limit(64 * 1024)
            .build();
        let mut d = dict_with(&small_limit, AbandonPolicy::Standard);
        d.values.set(3600, 4); // 87.9% distinct at 4K -> below 90% floor
        d.took(4096, 4096, 4096 * 4);
        assert_eq!(d.check(), Decision::Keep);
        d.values.set(12_000, 4); // 73.2% distinct at 16K, 48 KiB < 64 KiB, exceeds E[D](16K, 16384)=10357
        d.took(12_288, 12_288, 12_288 * 4);
        assert_eq!(d.check(), Decision::Restart);
    }

    #[test]
    fn entry_bytes_cost_model_scales_with_entry_width() {
        // Same 85% distinct ratio at 16K, exceeding coupon-collector capacity:
        // - 4-byte entries: cost_ratio = 0.85 + 14/32 = 1.2875 > 0.95 -> Restart
        // - 36-byte entries: cost_ratio = 0.85 + 14/288 = 0.899 <= 0.95 -> Keep
        let small_4b = WriterProperties::builder()
            .set_dictionary_page_size_limit(64 * 1024)
            .build();
        let mut d4 = dict_with(&small_4b, AbandonPolicy::Standard);
        d4.values.set(13_926, 4);
        d4.took(16_384, 16_384, 16_384 * 4);
        assert_eq!(d4.check(), Decision::Restart);

        let props_36b = WriterProperties::default(); // 1 MiB -> c=29127, E[D](16K)=12535 < 13926
        let mut d36 = dict_with(&props_36b, AbandonPolicy::Standard);
        d36.values.set(13_926, 36);
        d36.took(16_384, 16_384, 16_384 * 36);
        assert_eq!(d36.check(), Decision::Keep);

        // 2-byte entries with 8,000 distinct values: keys alone are 13/16 = 81% of PLAIN,
        // capped by effective_capacity -> Restart
        let mut d2 = dict_with(&WriterProperties::default(), AbandonPolicy::Standard);
        d2.values.set(8_000, 2);
        d2.took(16_384, 16_384, 16_384 * 2);
        assert_eq!(d2.check(), Decision::Restart);

        // 1-byte entries (at most 256 distinct): d/n = 1.56% <= 25% -> Keep
        let mut d1 = dict_with(&WriterProperties::default(), AbandonPolicy::Standard);
        d1.values.set(256, 1);
        d1.took(16_384, 16_384, 16_384);
        assert_eq!(d1.check(), Decision::Keep);
    }

    #[test]
    fn v2_fallback_policies_map_and_behave_as_designed() {
        let v1 = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .build();
        let v2 = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .build();
        let v2_plain = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::PLAIN)
            .build();
        let v2_explicit_delta = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY)
            .build();

        let int64 = col_descr(PhysicalType::INT64, None, None, None);
        let float64 = col_descr(PhysicalType::DOUBLE, None, None, None);
        let utf8 = col_descr(
            PhysicalType::BYTE_ARRAY,
            None,
            Some(LogicalType::String),
            Some(ConvertedType::UTF8),
        );
        let raw_flba = col_descr(PhysicalType::FIXED_LEN_BYTE_ARRAY, Some(16), None, None);
        let decimal_flba = col_descr(
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(13),
            Some(LogicalType::Decimal(DecimalType {
                scale: 2,
                precision: 30,
            })),
            Some(ConvertedType::DECIMAL),
        );
        let float16_flba = col_descr(
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(2),
            Some(LogicalType::Float16),
            None,
        );
        let interval_flba = col_descr(
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(12),
            None,
            Some(ConvertedType::INTERVAL),
        );

        assert_eq!(AbandonPolicy::of(&int64, &v1), AbandonPolicy::Standard);
        assert_eq!(
            AbandonPolicy::of(&int64, &v2),
            AbandonPolicy::DeltaBinaryPacked
        );
        assert_eq!(
            AbandonPolicy::of(&int64, &v2_plain),
            AbandonPolicy::Standard
        );
        assert_eq!(AbandonPolicy::of(&float64, &v2), AbandonPolicy::Standard);
        assert_eq!(AbandonPolicy::of(&utf8, &v2), AbandonPolicy::DeltaByteArray);
        assert_eq!(
            AbandonPolicy::of(&raw_flba, &v2),
            AbandonPolicy::DeltaByteArray
        );
        assert_eq!(
            AbandonPolicy::of(&decimal_flba, &v1),
            AbandonPolicy::Standard
        );
        assert_eq!(
            AbandonPolicy::of(&decimal_flba, &v2),
            AbandonPolicy::LimitOnly
        );
        assert_eq!(
            AbandonPolicy::of(&float16_flba, &v2),
            AbandonPolicy::LimitOnly
        );
        assert_eq!(
            AbandonPolicy::of(&interval_flba, &v2),
            AbandonPolicy::LimitOnly
        );
        assert_eq!(
            AbandonPolicy::of(&decimal_flba, &v2_explicit_delta),
            AbandonPolicy::DeltaByteArray
        );

        // DeltaBinaryPacked abandons more readily than Standard (cost_ratio = 0.70 + 14/64 = 0.919)
        let limit_128k = WriterProperties::builder()
            .set_dictionary_page_size_limit(128 * 1024)
            .build();
        let mut d_std = dict_with(&limit_128k, AbandonPolicy::Standard);
        d_std.values.set(11_469, 8);
        d_std.took(16_384, 16_384, 16_384 * 8);
        assert_eq!(d_std.check(), Decision::Keep);

        let mut d_dbp = dict_with(&limit_128k, AbandonPolicy::DeltaBinaryPacked);
        d_dbp.values.set(11_469, 8);
        d_dbp.took(16_384, 16_384, 16_384 * 8);
        assert_eq!(d_dbp.check(), Decision::Restart);

        // DeltaByteArray is more conservative than Standard (36B strings, 94% distinct -> cost_ratio = 0.989)
        let mut d_str_std = dict_with(&v1, AbandonPolicy::Standard);
        d_str_std.values.set(15_400, 36);
        d_str_std.took(16_384, 16_384, 16_384 * 36);
        assert_eq!(d_str_std.check(), Decision::Restart);

        let mut d_str_dba = dict_with(&v2, AbandonPolicy::DeltaByteArray);
        d_str_dba.values.set(15_400, 36);
        d_str_dba.took(16_384, 16_384, 16_384 * 36);
        assert_eq!(d_str_dba.check(), Decision::Keep);

        // LimitOnly skips 4K and 16K ratio abandonment, only falling back at dictionary_limit
        // or abandoning on hash-collision probe length
        let mut d_lim = dict_with(&v2, AbandonPolicy::LimitOnly);
        d_lim.values.set(4096, 16);
        d_lim.took(4096, 4096, 4096 * 16);
        assert_eq!(d_lim.check(), Decision::Keep);
        d_lim.values.set(16_384, 16);
        d_lim.took(12_288, 12_288, 12_288 * 16);
        assert_eq!(d_lim.check(), Decision::Keep);
        d_lim.values.set(65_536, 16); // 1 MiB == dictionary_limit
        d_lim.took(49_152, 49_152, 49_152 * 16);
        assert_eq!(d_lim.check(), Decision::Fallback);

        let mut d_probe = dict_with(&v2, AbandonPolicy::LimitOnly);
        d_probe.values.set(100, 16);
        d_probe.values.max_probe = 33;
        d_probe.took(4096, 4096, 4096 * 16);
        assert_eq!(d_probe.check(), Decision::Restart);
    }
}
