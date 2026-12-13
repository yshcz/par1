//! Structure-aware Thrift Compact Protocol generator, non-canonical emitter,
//! token-aware mutator, and seeded parallel test runner for differential tests.
//!
//! Environment controls (matching `par1-writer`'s verification suite):
//! - `PAR1_SEED`: base seed as decimal, `0x`-prefixed hex, or `random`
//!   (default `0`). When `PAR1_CASES=1`, this exact seed runs unmixed so
//!   printed reproduction commands replay the identical case.
//! - `PAR1_CASES`: number of randomized cases to run per test (default varies
//!   by test so CI finishes in roughly a second).
//! - `PAR1_THREADS`: worker threads for `std::thread::scope` (`auto` or a
//!   positive integer, default `1`).

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::thrift::{Decoder, ElementType, FieldType, MAX_SKIP_DEPTH, ThriftResult};

/// Deterministic SplitMix64 generator.
#[derive(Debug, Clone)]
pub(crate) struct DiffRng(u64);

impl DiffRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64_one(self.0)
    }

    #[inline]
    pub(crate) fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        (self.next_u64() % n as u64) as usize
    }

    #[inline]
    pub(crate) fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        debug_assert!(lo <= hi_inclusive);
        lo + self.below(hi_inclusive - lo + 1)
    }

    /// True with probability `percent / 100`.
    #[inline]
    pub(crate) fn chance(&mut self, percent: u8) -> bool {
        if percent == 0 {
            return false;
        }
        if percent >= 100 {
            return true;
        }
        (self.next_u64() % 100) < u64::from(percent)
    }

    #[inline]
    pub(crate) fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.below(i + 1);
            slice.swap(i, j);
        }
    }

    /// Boundary-weighted `u64` covering every varint width (`1..=10` bytes).
    pub(crate) fn boundary_u64(&mut self) -> u64 {
        match self.below(12) {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => i64::MAX as u64,
            4 => (i64::MAX as u64) + 1,
            5..=7 => {
                // Exact 7-bit varint width boundary: 2^(7*k) + {-1, 0, +1}.
                let k = self.range_usize(1, 9) as u32;
                let p = 1u64 << (k * 7);
                match self.below(3) {
                    0 => p - 1,
                    1 => p,
                    _ => p.saturating_add(1),
                }
            }
            _ => {
                // Uniformly choose a varint width in 1..=10 bytes.
                let width = self.range_usize(1, 10) as u32;
                let bits = (width * 7).min(64);
                let mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                self.next_u64() & mask
            }
        }
    }

    /// Boundary-weighted `i64` covering zigzag varint widths `1..=10`.
    pub(crate) fn boundary_i64(&mut self) -> i64 {
        match self.below(10) {
            0 => 0,
            1 => -1,
            2 => 1,
            3 => i64::MIN,
            4 => i64::MAX,
            5 => *self.pick(&[-64, 63, 64, -65, -8192, 8191, 8192, -8193]),
            _ => {
                let zz = self.boundary_u64();
                ((zz >> 1) as i64) ^ -((zz & 1) as i64)
            }
        }
    }

    /// Boundary-weighted `i32` covering zigzag varint widths `1..=5`.
    pub(crate) fn boundary_i32(&mut self) -> i32 {
        match self.below(10) {
            0 => 0,
            1 => -1,
            2 => 1,
            3 => i32::MIN,
            4 => i32::MAX,
            5 => *self.pick(&[-64, 63, 64, -65, -8192, 8191, 8192, -8193]),
            _ => {
                let width = self.range_usize(1, 5) as u32;
                let bits = (width * 7).min(32);
                let mask = if bits == 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                };
                let zz = (self.next_u64() as u32) & mask;
                ((zz >> 1) as i32) ^ -((zz & 1) as i32)
            }
        }
    }

    /// Boundary-weighted `i16` covering zigzag varint widths `1..=3`.
    pub(crate) fn boundary_i16(&mut self) -> i16 {
        match self.below(10) {
            0 => 0,
            1 => -1,
            2 => 1,
            3 => i16::MIN,
            4 => i16::MAX,
            5 => *self.pick(&[-64, 63, 64, -65, -8192, 8191, 8192, -8193]),
            _ => {
                let width = self.range_usize(1, 3) as u32;
                let bits = (width * 7).min(16);
                let mask = if bits == 16 {
                    u16::MAX
                } else {
                    (1u16 << bits) - 1
                };
                let zz = (self.next_u64() as u16) & mask;
                ((zz >> 1) as i16) ^ -((zz & 1) as i16)
            }
        }
    }

    /// Boundary-weighted `f64` returned as raw IEEE 754 bits.
    pub(crate) fn boundary_f64_bits(&mut self) -> u64 {
        match self.below(10) {
            0 => 0.0f64.to_bits(),
            1 => (-0.0f64).to_bits(),
            2 => f64::MIN_POSITIVE.to_bits(),
            3 => 1u64, // smallest positive subnormal
            4 => f64::INFINITY.to_bits(),
            5 => f64::NEG_INFINITY.to_bits(),
            6 => f64::NAN.to_bits(),
            7 => 0x7ff0_0000_0000_0001, // signaling NaN payload
            8 => 0xfff8_1234_5678_9abc, // negative quiet NaN payload
            _ => self.next_u64(),
        }
    }

    /// Boundary-weighted binary payload seeded with fake Thrift framing bytes.
    pub(crate) fn boundary_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = match self.below(10) {
            0 => 0,
            1 => 1,
            2 => 14.min(max_len),
            3 => 15.min(max_len),
            4 => 127.min(max_len),
            5 => 128.min(max_len),
            6 => self.below(17.min(max_len + 1)),
            _ => self.below(max_len + 1),
        };
        let mode = self.below(4);
        (0..len)
            .map(|_| match mode {
                0 => *self.pick(&[0x00, 0x01, 0x15, 0x18, 0x1c, 0x7f, 0x80, 0xf0, 0xff]),
                1 => 0x00,
                2 => 0x80,
                _ => self.next_u64() as u8,
            })
            .collect()
    }

    /// Valid UTF-8 string exercising 1-, 2-, 3-, and 4-byte code-point bounds.
    pub(crate) fn boundary_utf8(&mut self, max_chars: usize) -> String {
        const BOUNDARY_CHARS: &[char] = &[
            '\0',
            'a',
            'z',
            '\u{7f}',
            '\u{80}',
            'é',
            '\u{7ff}',
            '\u{800}',
            '€',
            '한',
            '\u{d7ff}',
            '\u{e000}',
            '\u{ffff}',
            '\u{10000}',
            '😀',
            '\u{10ffff}',
        ];
        let count = match self.below(6) {
            0 => 0,
            1 => 1,
            2 => self.below(8.min(max_chars + 1)),
            _ => self.below(max_chars + 1),
        };
        let mut s = String::with_capacity(count * 2);
        for _ in 0..count {
            if self.chance(70) {
                s.push(*self.pick(BOUNDARY_CHARS));
            } else {
                s.push(char::from(b'a' + (self.next_u64() % 26) as u8));
            }
        }
        s
    }
}

#[inline]
const fn mix64_one(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
pub(crate) const fn derive_case_seed(base: u64, index: usize) -> u64 {
    if index == 0 {
        base
    } else {
        mix64_one(base.wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
    }
}

fn entropy_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(nanos);
    h.write_u32(std::process::id());
    mix64_one(h.finish() ^ nanos)
}

fn parse_seed_env(default_seed: u64) -> (u64, bool) {
    let Ok(raw) = std::env::var("PAR1_SEED") else {
        return (default_seed, false);
    };
    let s = raw.trim();
    if s.eq_ignore_ascii_case("random") {
        return (entropy_seed(), true);
    }
    let parsed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse::<u64>()
    };
    let seed = parsed.unwrap_or_else(|e| panic!("invalid PAR1_SEED={raw:?}: {e}"));
    (seed, true)
}

fn parse_cases_env(default_cases: usize) -> usize {
    let Ok(raw) = std::env::var("PAR1_CASES") else {
        return default_cases;
    };
    raw.trim()
        .parse::<usize>()
        .unwrap_or_else(|e| panic!("invalid PAR1_CASES={raw:?}: {e}"))
}

fn parse_threads_env() -> usize {
    let Ok(raw) = std::env::var("PAR1_THREADS") else {
        return 1;
    };
    let s = raw.trim();
    if s.eq_ignore_ascii_case("auto") {
        return std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
    }
    s.parse::<usize>()
        .ok()
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            panic!("invalid PAR1_THREADS={raw:?}: expected positive integer or auto")
        })
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

/// Runs `past_failures` followed by `PAR1_CASES` (or `default_cases`) seeded
/// cases derived from `PAR1_SEED` (or `default_seed`), optionally sharded
/// across `PAR1_THREADS` workers. Any panic reports the exact single-case
/// reproduction command.
pub(crate) fn run_cases<F>(
    test_path: &str,
    default_seed: u64,
    default_cases: usize,
    past_failures: &[u64],
    f: F,
) where
    F: Fn(u64) + Sync,
{
    let (base_seed, explicit_seed) = parse_seed_env(default_seed);
    let cases = parse_cases_env(default_cases);
    let threads = parse_threads_env().min(cases.max(1));

    let run_one = |seed: u64, label: &str| {
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            let msg = panic_message(payload);
            panic!(
                "{test_path} failed ({label}, seed=0x{seed:016x}): {msg}\n\
                 repro: PAR1_SEED=0x{seed:016x} PAR1_CASES=1 cargo test -p par1-format --lib {test_path}"
            );
        }
    };

    // Always replay recorded regression seeds unless the caller asked for a
    // single targeted reproduction run (`PAR1_SEED=... PAR1_CASES=1`).
    if !(explicit_seed && cases == 1) {
        for &seed in past_failures {
            run_one(seed, "regression");
        }
    }

    if cases == 0 {
        return;
    }

    if threads == 1 {
        for i in 0..cases {
            run_one(derive_case_seed(base_seed, i), &format!("case {i}"));
        }
        return;
    }

    let failed = AtomicBool::new(false);
    let chunk = cases.div_ceil(threads);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let start = t * chunk;
            let end = (start + chunk).min(cases);
            if start >= end {
                continue;
            }
            let f = &f;
            let failed = &failed;
            let first_err = &first_err;
            scope.spawn(move || {
                for i in start..end {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let seed = derive_case_seed(base_seed, i);
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
                        let msg = panic_message(payload);
                        let full = format!(
                            "{test_path} failed (case {i}, seed=0x{seed:016x}): {msg}\n\
                             repro: PAR1_SEED=0x{seed:016x} PAR1_CASES=1 cargo test -p par1-format --lib {test_path}"
                        );
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(full);
                        }
                        failed.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            });
        }
    });
    if let Some(msg) = first_err.into_inner().unwrap() {
        panic!("{msg}");
    }
}

/// Generic Thrift Compact Protocol value tree for differential comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ThriftVal {
    Bool(bool),
    Byte(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    /// IEEE 754 bit pattern so `NaN` payloads and `-0.0` compare strictly.
    Double(u64),
    Binary(Vec<u8>),
    List(ElementType, Vec<ThriftVal>),
    Set(ElementType, Vec<ThriftVal>),
    Map(ElementType, ElementType, Vec<(ThriftVal, ThriftVal)>),
    Struct(Vec<(i16, ThriftVal)>),
    Uuid([u8; 16]),
    /// Raw skipped wire bytes for container/scalar types that `par1` skips
    /// rather than reading (`Set`, `Map`, `Uuid`).
    Skipped(Vec<u8>),
}

impl ThriftVal {
    pub(crate) const fn element_type(&self) -> ElementType {
        match self {
            Self::Bool(_) => ElementType::Bool,
            Self::Byte(_) => ElementType::Byte,
            Self::I16(_) => ElementType::I16,
            Self::I32(_) => ElementType::I32,
            Self::I64(_) => ElementType::I64,
            Self::Double(_) => ElementType::Double,
            Self::Binary(_) => ElementType::Binary,
            Self::List(..) => ElementType::List,
            Self::Set(..) => ElementType::Set,
            Self::Map(..) => ElementType::Map,
            Self::Struct(_) => ElementType::Struct,
            Self::Uuid(_) => ElementType::Uuid,
            Self::Skipped(_) => panic!("Skipped cannot be re-emitted as a typed element"),
        }
    }

    /// True when the tree uses only types that `par1`'s `StructEncoder` emits
    /// (everything except `Set`, `Map`, and `Uuid`).
    pub(crate) fn is_par1_encodable(&self) -> bool {
        match self {
            Self::Bool(_)
            | Self::Byte(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::Double(_)
            | Self::Binary(_) => true,
            Self::List(elem, items) => {
                !matches!(
                    elem,
                    ElementType::Set | ElementType::Map | ElementType::Uuid
                ) && items.iter().all(Self::is_par1_encodable)
            }
            Self::Struct(fields) => fields.iter().all(|(_, v)| v.is_par1_encodable()),
            Self::Set(..) | Self::Map(..) | Self::Uuid(_) | Self::Skipped(_) => false,
        }
    }

    /// True when `apache thrift` 0.25.0 `TCompactOutputProtocol::write_field_header`
    /// can encode this value without overflowing its unchecked `i16` delta
    /// subtraction (`field_id - last_write_field_id`).
    pub(crate) fn is_apache_thrift_encodable(fields: &[(i16, Self)]) -> bool {
        let mut last = 0i16;
        for (id, v) in fields {
            if id.checked_sub(last).is_none() {
                return false;
            }
            last = *id;
            if !v.nested_apache_thrift_encodable() {
                return false;
            }
        }
        true
    }

    fn nested_apache_thrift_encodable(&self) -> bool {
        match self {
            Self::List(_, items) | Self::Set(_, items) => {
                items.iter().all(Self::nested_apache_thrift_encodable)
            }
            Self::Map(_, _, pairs) => pairs.iter().all(|(k, v)| {
                k.nested_apache_thrift_encodable() && v.nested_apache_thrift_encodable()
            }),
            Self::Struct(fields) => Self::is_apache_thrift_encodable(fields),
            Self::Skipped(_) => false,
            _ => true,
        }
    }

    /// True when `par1`'s `StructEncoder` and `apache thrift` 0.25.0 produce
    /// identical wire bytes: `thrift` 0.25.0 uses a long header for
    /// `delta == 15` (`field_delta < 15`) and emits `0x01` instead of `0x02`
    /// for `list<bool>` element types.
    pub(crate) fn has_identical_wire_bytes(fields: &[(i16, Self)]) -> bool {
        let mut last = 0i16;
        for (id, v) in fields {
            let Some(delta) = id.checked_sub(last) else {
                return false;
            };
            if delta == 15 {
                return false;
            }
            last = *id;
            if !v.nested_identical_wire_bytes() {
                return false;
            }
        }
        true
    }

    fn nested_identical_wire_bytes(&self) -> bool {
        match self {
            Self::List(ElementType::Bool, _) => false,
            Self::List(_, items) => items.iter().all(Self::nested_identical_wire_bytes),
            Self::Struct(fields) => Self::has_identical_wire_bytes(fields),
            Self::Set(..) | Self::Map(..) | Self::Uuid(_) | Self::Skipped(_) => false,
            _ => true,
        }
    }
}

/// Parses a wire Thrift struct into `Vec<(i16, ThriftVal)>` using `par1`'s
/// `Decoder` (`Set`/`Map`/`Uuid` are skipped and stored as `Skipped`).
pub(crate) fn parse_struct_for_test(
    r: &mut Decoder<'_>,
    depth: u8,
) -> ThriftResult<Vec<(i16, ThriftVal)>> {
    let depth = depth
        .checked_sub(1)
        .ok_or(crate::thrift::ThriftError::DepthLimit)?;
    let mut last = 0i16;
    let mut fields = Vec::new();
    while let Some(f) = r.next_field(&mut last)? {
        let val = match f.ty {
            FieldType::BooleanTrue => ThriftVal::Bool(true),
            FieldType::BooleanFalse => ThriftVal::Bool(false),
            FieldType::Byte => ThriftVal::Byte(r.i8()?),
            FieldType::I16 => ThriftVal::I16(r.i16()?),
            FieldType::I32 => ThriftVal::I32(r.i32()?),
            FieldType::I64 => ThriftVal::I64(r.i64()?),
            FieldType::Double => ThriftVal::Double(r.double()?.to_bits()),
            FieldType::Binary => ThriftVal::Binary(r.binary()?.to_vec()),
            FieldType::List => parse_list_for_test(r, depth)?,
            FieldType::Struct => ThriftVal::Struct(parse_struct_for_test(r, depth)?),
            FieldType::Set | FieldType::Map | FieldType::Uuid => {
                let start = r.as_slice();
                r.skip_value_depth(f.ty, depth)?;
                let len = start.len() - r.remaining();
                ThriftVal::Skipped(start[..len].to_vec())
            }
            FieldType::Stop => unreachable!("next_field returns None on stop"),
        };
        fields.push((f.id, val));
    }
    Ok(fields)
}

fn parse_list_for_test(r: &mut Decoder<'_>, depth: u8) -> ThriftResult<ThriftVal> {
    let depth = depth
        .checked_sub(1)
        .ok_or(crate::thrift::ThriftError::DepthLimit)?;
    let h = r.list_header()?;
    let mut items = Vec::with_capacity(h.len.min(1024));
    for _ in 0..h.len {
        let item = match h.elem {
            ElementType::Bool => ThriftVal::Bool(r.bool()?),
            ElementType::Byte => ThriftVal::Byte(r.i8()?),
            ElementType::I16 => ThriftVal::I16(r.i16()?),
            ElementType::I32 => ThriftVal::I32(r.i32()?),
            ElementType::I64 => ThriftVal::I64(r.i64()?),
            ElementType::Double => ThriftVal::Double(r.double()?.to_bits()),
            ElementType::Binary => ThriftVal::Binary(r.binary()?.to_vec()),
            ElementType::List => parse_list_for_test(r, depth)?,
            ElementType::Struct => ThriftVal::Struct(parse_struct_for_test(r, depth)?),
            ElementType::Set => {
                let start = r.as_slice();
                r.skip_value_depth(FieldType::Set, depth)?;
                ThriftVal::Skipped(start[..start.len() - r.remaining()].to_vec())
            }
            ElementType::Map => {
                let start = r.as_slice();
                r.skip_value_depth(FieldType::Map, depth)?;
                ThriftVal::Skipped(start[..start.len() - r.remaining()].to_vec())
            }
            ElementType::Uuid => {
                let start = r.as_slice();
                r.skip_value_depth(FieldType::Uuid, depth)?;
                ThriftVal::Skipped(start[..start.len() - r.remaining()].to_vec())
            }
        };
        items.push(item);
    }
    Ok(ThriftVal::List(h.elem, items))
}

/// Controls random `ThriftVal` tree generation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GenOpts {
    pub(crate) max_depth: usize,
    pub(crate) max_fields: usize,
    pub(crate) max_list_len: usize,
    pub(crate) max_binary_len: usize,
    pub(crate) node_budget: usize,
    pub(crate) allow_skip_only_types: bool,
    pub(crate) allow_negative_and_dup_ids: bool,
}

impl Default for GenOpts {
    fn default() -> Self {
        Self {
            max_depth: 5,
            max_fields: 12,
            max_list_len: 20,
            max_binary_len: 160,
            node_budget: 96,
            allow_skip_only_types: true,
            allow_negative_and_dup_ids: true,
        }
    }
}

const ALL_ELEMS: &[ElementType] = &[
    ElementType::Bool,
    ElementType::Byte,
    ElementType::I16,
    ElementType::I32,
    ElementType::I64,
    ElementType::Double,
    ElementType::Binary,
    ElementType::List,
    ElementType::Set,
    ElementType::Map,
    ElementType::Struct,
    ElementType::Uuid,
];

const PAR1_ELEMS: &[ElementType] = &[
    ElementType::Bool,
    ElementType::Byte,
    ElementType::I16,
    ElementType::I32,
    ElementType::I64,
    ElementType::Double,
    ElementType::Binary,
    ElementType::List,
    ElementType::Struct,
];

const SCALAR_ALL_ELEMS: &[ElementType] = &[
    ElementType::Bool,
    ElementType::Byte,
    ElementType::I16,
    ElementType::I32,
    ElementType::I64,
    ElementType::Double,
    ElementType::Binary,
    ElementType::Uuid,
];

const SCALAR_PAR1_ELEMS: &[ElementType] = &[
    ElementType::Bool,
    ElementType::Byte,
    ElementType::I16,
    ElementType::I32,
    ElementType::I64,
    ElementType::Double,
    ElementType::Binary,
];

/// Generates a random, boundary-weighted Thrift struct.
pub(crate) fn gen_struct(rng: &mut DiffRng, opts: GenOpts) -> Vec<(i16, ThriftVal)> {
    let mut budget = opts.node_budget;
    gen_struct_inner(rng, opts, opts.max_depth, &mut budget)
}

fn gen_field_id(rng: &mut DiffRng, last: i16, allow_neg_dup: bool) -> i16 {
    if !allow_neg_dup {
        let delta = match rng.below(6) {
            0..=2 => 1,
            3 => rng.range_usize(2, 14) as i16,
            4 => 15,
            _ => rng.range_usize(16, 40) as i16,
        };
        return last.saturating_add(delta);
    }
    match rng.below(12) {
        0..=3 => last.saturating_add(1),
        4..=5 => last.saturating_add(rng.range_usize(2, 14) as i16),
        6 => last.saturating_add(15), // short-delta boundary (15)
        7 => last.saturating_add(16), // first long-delta positive step
        8 => last,                    // duplicate id (delta == 0)
        9 => last.saturating_sub(rng.range_usize(1, 20) as i16),
        10 => *rng.pick(&[
            i16::MIN,
            i16::MIN + 1,
            -1,
            0,
            i16::MAX - 15,
            i16::MAX - 1,
            i16::MAX,
        ]),
        _ => rng.boundary_i16(),
    }
}

fn gen_struct_inner(
    rng: &mut DiffRng,
    opts: GenOpts,
    depth: usize,
    budget: &mut usize,
) -> Vec<(i16, ThriftVal)> {
    let count = if *budget == 0 || rng.chance(10) {
        0
    } else {
        rng.range_usize(1, opts.max_fields.min(*budget))
    };
    let mut fields = Vec::with_capacity(count);
    let mut last = 0i16;
    for _ in 0..count {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        let id = gen_field_id(rng, last, opts.allow_negative_and_dup_ids);
        last = id;
        let elem = pick_elem(rng, opts, depth, *budget);
        let val = gen_val(rng, elem, opts, depth, budget);
        fields.push((id, val));
    }
    fields
}

fn pick_elem(rng: &mut DiffRng, opts: GenOpts, depth: usize, budget: usize) -> ElementType {
    let pool = match (depth > 0 && budget > 0, opts.allow_skip_only_types) {
        (true, true) => ALL_ELEMS,
        (true, false) => PAR1_ELEMS,
        (false, true) => SCALAR_ALL_ELEMS,
        (false, false) => SCALAR_PAR1_ELEMS,
    };
    *rng.pick(pool)
}

fn pick_container_len(rng: &mut DiffRng, max_len: usize, budget: usize) -> usize {
    let cap = max_len.min(budget);
    if cap == 0 {
        return 0;
    }
    match rng.below(10) {
        0 => 0,
        1 => 1,
        2 => 14.min(cap),
        3 => 15.min(cap),
        4 => 16.min(cap),
        _ => rng.below(cap.min(8) + 1),
    }
}

fn gen_val(
    rng: &mut DiffRng,
    elem: ElementType,
    opts: GenOpts,
    depth: usize,
    budget: &mut usize,
) -> ThriftVal {
    match elem {
        ElementType::Bool => ThriftVal::Bool(rng.chance(50)),
        ElementType::Byte => ThriftVal::Byte(match rng.below(6) {
            0 => 0,
            1 => -1,
            2 => 1,
            3 => i8::MIN,
            4 => i8::MAX,
            _ => rng.next_u64() as i8,
        }),
        ElementType::I16 => ThriftVal::I16(rng.boundary_i16()),
        ElementType::I32 => ThriftVal::I32(rng.boundary_i32()),
        ElementType::I64 => ThriftVal::I64(rng.boundary_i64()),
        ElementType::Double => ThriftVal::Double(rng.boundary_f64_bits()),
        ElementType::Binary => ThriftVal::Binary(rng.boundary_bytes(opts.max_binary_len)),
        ElementType::Uuid => {
            let mut u = [0u8; 16];
            u[..8].copy_from_slice(&rng.next_u64().to_le_bytes());
            u[8..].copy_from_slice(&rng.next_u64().to_le_bytes());
            ThriftVal::Uuid(u)
        }
        ElementType::List | ElementType::Set => {
            let next_depth = depth.saturating_sub(1);
            let inner = pick_elem(rng, opts, next_depth, *budget);
            let len = pick_container_len(rng, opts.max_list_len, *budget);
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                if *budget == 0 {
                    break;
                }
                *budget -= 1;
                items.push(gen_val(rng, inner, opts, next_depth, budget));
            }
            if elem == ElementType::List {
                ThriftVal::List(inner, items)
            } else {
                ThriftVal::Set(inner, items)
            }
        }
        ElementType::Map => {
            let next_depth = depth.saturating_sub(1);
            let k_elem = pick_elem(rng, opts, next_depth, *budget);
            let v_elem = pick_elem(rng, opts, next_depth, *budget);
            let len = pick_container_len(rng, opts.max_list_len / 2, *budget / 2);
            let mut pairs = Vec::with_capacity(len);
            for _ in 0..len {
                if *budget < 2 {
                    break;
                }
                *budget -= 2;
                let k = gen_val(rng, k_elem, opts, next_depth, budget);
                let v = gen_val(rng, v_elem, opts, next_depth, budget);
                pairs.push((k, v));
            }
            ThriftVal::Map(k_elem, v_elem, pairs)
        }
        ElementType::Struct => {
            let next_depth = depth.saturating_sub(1);
            ThriftVal::Struct(gen_struct_inner(rng, opts, next_depth, budget))
        }
    }
}

/// Generates a wire-encoded struct nested `target_depth` container levels deep
/// (mixing structs, lists, sets, and maps) to exercise `MAX_SKIP_DEPTH` bounds.
pub(crate) fn gen_deep_nested_bytes(rng: &mut DiffRng, target_depth: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(target_depth * 3 + 4);
    let mut closes = 0usize;
    for level in 0..target_depth.saturating_sub(1) {
        let next_is_last = level + 2 == target_depth;
        if next_is_last || rng.chance(55) {
            // Struct field id 1, type Struct (0x1c).
            out.push(0x1c);
            closes += 1;
        } else {
            match rng.below(3) {
                0 => {
                    // field 1: list<struct> of len 1 -> consumes 2 levels (list + struct).
                    out.extend_from_slice(&[0x19, 0x1c]);
                    closes += 1;
                }
                1 => {
                    // field 1: set<struct> of len 1.
                    out.extend_from_slice(&[0x1a, 0x1c]);
                    closes += 1;
                }
                _ => {
                    // field 1: map<byte, struct> of len 1.
                    out.extend_from_slice(&[0x1b, 0x01, 0x3c, 0x2a]);
                    closes += 1;
                }
            }
        }
    }
    out.resize(out.len() + closes + 1, 0x00);
    out
}

/// Per-node probabilistic non-canonical encoding policy.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct EmitPolicy {
    /// Emit long field header (`0x0t` + zigzag id) even when `delta` fits `1..=15`.
    pub(crate) long_header_pct: u8,
    /// Emit long list/set header (`0xf_` + uvarint len) even when `len < 15`.
    pub(crate) long_list_pct: u8,
    /// Pad varints with trailing `0x80` continuation zeros.
    pub(crate) padded_varint_pct: u8,
    /// Maximum byte width for padded `i16`/`i32`/length varints (`5` stays
    /// within Apache `thrift`'s `read_varint32`, `10` exercises `par1`'s full
    /// 64-bit varint reader).
    pub(crate) max_i32_varint_len: usize,
    /// Emit `bool` element type nibble as `1` instead of `2`.
    pub(crate) bool_tag_one_pct: u8,
    /// Emit empty `list` as single `0x00` byte (fastparquet quirk).
    pub(crate) zero_empty_list_pct: u8,
    /// Emit `false` inside collections as `0x00` instead of `0x02`.
    pub(crate) zero_false_pct: u8,
    /// Randomly swap / partially shuffle fields of a struct.
    pub(crate) shuffle_pct: u8,
    /// Insert random unknown high-id fields at arbitrary positions inside a struct.
    pub(crate) unknown_mid_pct: u8,
    /// Do not inject unknown fields into single-field struct-valued unions
    /// (such as Parquet `LogicalType`, `ColumnOrder`, `TimeUnit`, or bloom unions).
    pub(crate) preserve_unions: bool,
    /// Duplicate an existing field at another position (off for `Fields`-based decoders).
    pub(crate) dup_field_pct: u8,
    /// Maximum trailing garbage bytes appended after the outer stop byte.
    pub(crate) trailing_max: usize,
}

impl EmitPolicy {
    pub(crate) const CANONICAL: Self = Self {
        long_header_pct: 0,
        long_list_pct: 0,
        padded_varint_pct: 0,
        max_i32_varint_len: 5,
        bool_tag_one_pct: 0,
        zero_empty_list_pct: 0,
        zero_false_pct: 0,
        shuffle_pct: 0,
        unknown_mid_pct: 0,
        preserve_unions: false,
        dup_field_pct: 0,
        trailing_max: 0,
    };

    /// Non-canonical encodings accepted by both `par1` and Apache `thrift` 0.25.0.
    pub(crate) const STANDARD_NON_CANONICAL: Self = Self {
        long_header_pct: 30,
        long_list_pct: 30,
        padded_varint_pct: 25,
        max_i32_varint_len: 5,
        bool_tag_one_pct: 50,
        zero_empty_list_pct: 0,
        zero_false_pct: 40,
        shuffle_pct: 35,
        unknown_mid_pct: 25,
        preserve_unions: false,
        dup_field_pct: 15,
        trailing_max: 32,
    };

    /// Full Parquet quirk profile (adds fastparquet `0x00` empty lists and
    /// up-to-10B padded varints; leaves duplicate fields off for `Fields`).
    pub(crate) const PARQUET_QUIRKS: Self = Self {
        long_header_pct: 20,
        long_list_pct: 20,
        padded_varint_pct: 18,
        max_i32_varint_len: 10,
        bool_tag_one_pct: 50,
        zero_empty_list_pct: 40,
        zero_false_pct: 40,
        shuffle_pct: 25,
        unknown_mid_pct: 20,
        preserve_unions: true,
        dup_field_pct: 0,
        trailing_max: 32,
    };
}

/// Kind of wire token recorded during emission for targeted mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenKind {
    FieldHeader,
    FieldIdVarint,
    I16Varint,
    I32Varint,
    I64Varint,
    LenVarint,
    ListHeader,
    MapTypes,
    BoolElem,
    BinaryPayload,
    Stop,
}

#[derive(Debug, Clone)]
pub(crate) struct TokenSpan {
    pub(crate) kind: TokenKind,
    pub(crate) range: Range<usize>,
}

/// Result of emitting a `ThriftVal` struct with recorded token spans.
#[derive(Debug, Clone)]
pub(crate) struct Emitted {
    pub(crate) bytes: Vec<u8>,
    pub(crate) tokens: Vec<TokenSpan>,
    pub(crate) trailing_len: usize,
}

impl Emitted {
    pub(crate) fn struct_bytes(&self) -> &[u8] {
        &self.bytes[..self.bytes.len() - self.trailing_len]
    }
}

/// Encodes `v` as an unsigned LEB128 varint padded with trailing zero groups
/// up to `target_len.min(10)` bytes.
pub(crate) fn emit_varint_padded(out: &mut Vec<u8>, mut v: u64, target_len: usize) {
    let target = target_len.clamp(1, 10);
    let mut written = 0usize;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        written += 1;
        if v == 0 && written >= target {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_varint(
    out: &mut Vec<u8>,
    tokens: &mut Vec<TokenSpan>,
    kind: TokenKind,
    v: u64,
    max_pad: usize,
    rng: &mut DiffRng,
    policy: EmitPolicy,
) {
    let start = out.len();
    let target = if policy.padded_varint_pct > 0 && rng.chance(policy.padded_varint_pct) {
        let cap = max_pad.clamp(1, 10);
        if rng.chance(25) {
            cap
        } else {
            rng.range_usize(1, cap)
        }
    } else {
        1
    };
    emit_varint_padded(out, v, target);
    tokens.push(TokenSpan {
        kind,
        range: start..out.len(),
    });
}

#[inline]
const fn zigzag_u64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn elem_nibble(elem: ElementType, rng: &mut DiffRng, policy: EmitPolicy) -> u8 {
    match elem {
        ElementType::Bool if rng.chance(policy.bool_tag_one_pct) => 1,
        other => other as u8,
    }
}

fn random_unknown_field(rng: &mut DiffRng, seq: i16) -> (i16, ThriftVal) {
    let id = match rng.below(4) {
        0 => 1000 + seq,
        1 => -1 - seq,
        2 => 200 + seq,
        _ => i16::MAX - seq,
    };
    let val = match rng.below(8) {
        0 => ThriftVal::Bool(rng.chance(50)),
        1 => ThriftVal::Byte(rng.next_u64() as i8),
        2 => ThriftVal::I32(rng.boundary_i32()),
        3 => ThriftVal::I64(rng.boundary_i64()),
        4 => ThriftVal::Double(rng.boundary_f64_bits()),
        5 => ThriftVal::Binary(rng.boundary_bytes(12)),
        6 => ThriftVal::Set(
            ElementType::I32,
            vec![ThriftVal::I32(1), ThriftVal::I32(-2)],
        ),
        _ => {
            if rng.chance(50) {
                ThriftVal::Map(
                    ElementType::Bool,
                    ElementType::Binary,
                    vec![(ThriftVal::Bool(false), ThriftVal::Binary(vec![0, 0xff]))],
                )
            } else {
                ThriftVal::Uuid([0x5a; 16])
            }
        }
    };
    (id, val)
}

/// Emits `fields` as a Thrift Compact struct according to `policy`, returning
/// wire bytes and token spans. `out_effective` (if needed) matches what a
/// generic decoder reads from `bytes` (before any `trailing_len` suffix).
pub(crate) fn emit_struct_with_tokens(
    fields: &[(i16, ThriftVal)],
    rng: &mut DiffRng,
    policy: EmitPolicy,
) -> Emitted {
    let mut bytes = Vec::new();
    let mut tokens = Vec::new();
    emit_struct_inner(&mut bytes, &mut tokens, fields, rng, policy, 0);
    let trailing_len = if policy.trailing_max > 0 && rng.chance(70) {
        let len = match rng.below(5) {
            0 => 0,
            1 => 1,
            2 => 15.min(policy.trailing_max),
            3 => 16.min(policy.trailing_max),
            _ => rng.range_usize(1, policy.trailing_max),
        };
        for _ in 0..len {
            bytes.push(rng.next_u64() as u8);
        }
        len
    } else {
        0
    };
    Emitted {
        bytes,
        tokens,
        trailing_len,
    }
}

fn emit_struct_inner(
    out: &mut Vec<u8>,
    tokens: &mut Vec<TokenSpan>,
    fields: &[(i16, ThriftVal)],
    rng: &mut DiffRng,
    policy: EmitPolicy,
    depth: usize,
) {
    let mut ordered = fields.to_vec();
    if ordered.len() >= 2 && rng.chance(policy.shuffle_pct) {
        match rng.below(3) {
            0 => {
                // Single adjacent swap: keeps prefix canonical to hit mid-struct fast->slow fallback.
                let i = rng.below(ordered.len() - 1);
                ordered.swap(i, i + 1);
            }
            1 => ordered.reverse(),
            _ => rng.shuffle(&mut ordered),
        }
    }
    if !ordered.is_empty() && rng.chance(policy.dup_field_pct) {
        let src = rng.below(ordered.len());
        let dst = rng.below(ordered.len() + 1);
        let dup = ordered[src].clone();
        ordered.insert(dst, dup);
    }
    let looks_like_union =
        policy.preserve_unions && matches!(ordered.as_slice(), [(_, ThriftVal::Struct(_))]);
    if depth < 4 && !looks_like_union && rng.chance(policy.unknown_mid_pct) {
        let n = rng.range_usize(1, 2);
        for k in 0..n {
            let pos = rng.below(ordered.len() + 1);
            ordered.insert(pos, random_unknown_field(rng, (depth * 4 + k) as i16));
        }
    }

    let mut last = 0i16;
    for (id, val) in &ordered {
        let ty_nibble = match val {
            ThriftVal::Bool(true) => 1,
            ThriftVal::Bool(false) => 2,
            ThriftVal::Skipped(_) => panic!("cannot emit Skipped directly"),
            other => other.element_type() as u8,
        };
        let delta = i32::from(*id) - i32::from(last);
        let hdr_start = out.len();
        let use_short = (1..=15).contains(&delta) && !rng.chance(policy.long_header_pct);
        if use_short {
            out.push(((delta as u8) << 4) | ty_nibble);
            tokens.push(TokenSpan {
                kind: TokenKind::FieldHeader,
                range: hdr_start..out.len(),
            });
        } else {
            out.push(ty_nibble);
            tokens.push(TokenSpan {
                kind: TokenKind::FieldHeader,
                range: hdr_start..out.len(),
            });
            push_varint(
                out,
                tokens,
                TokenKind::FieldIdVarint,
                zigzag_u64(i64::from(*id)),
                policy.max_i32_varint_len,
                rng,
                policy,
            );
        }
        last = *id;
        if !matches!(val, ThriftVal::Bool(_)) {
            emit_val_inner(out, tokens, val, rng, policy, depth + 1);
        }
    }

    let stop_pos = out.len();
    out.push(0x00);
    tokens.push(TokenSpan {
        kind: TokenKind::Stop,
        range: stop_pos..out.len(),
    });
}

fn emit_val_inner(
    out: &mut Vec<u8>,
    tokens: &mut Vec<TokenSpan>,
    val: &ThriftVal,
    rng: &mut DiffRng,
    policy: EmitPolicy,
    depth: usize,
) {
    match val {
        ThriftVal::Bool(b) => {
            let start = out.len();
            let byte = match (*b, rng.chance(policy.zero_false_pct)) {
                (true, _) => 1,
                (false, true) => 0,
                (false, false) => 2,
            };
            out.push(byte);
            tokens.push(TokenSpan {
                kind: TokenKind::BoolElem,
                range: start..out.len(),
            });
        }
        ThriftVal::Byte(b) => out.push(*b as u8),
        ThriftVal::I16(i) => push_varint(
            out,
            tokens,
            TokenKind::I16Varint,
            zigzag_u64(i64::from(*i)),
            policy.max_i32_varint_len,
            rng,
            policy,
        ),
        ThriftVal::I32(i) => push_varint(
            out,
            tokens,
            TokenKind::I32Varint,
            zigzag_u64(i64::from(*i)),
            policy.max_i32_varint_len,
            rng,
            policy,
        ),
        ThriftVal::I64(i) => push_varint(
            out,
            tokens,
            TokenKind::I64Varint,
            zigzag_u64(*i),
            10,
            rng,
            policy,
        ),
        ThriftVal::Double(bits) => out.extend_from_slice(&bits.to_le_bytes()),
        ThriftVal::Binary(b) => {
            push_varint(
                out,
                tokens,
                TokenKind::LenVarint,
                b.len() as u64,
                policy.max_i32_varint_len,
                rng,
                policy,
            );
            let start = out.len();
            out.extend_from_slice(b);
            if !b.is_empty() {
                tokens.push(TokenSpan {
                    kind: TokenKind::BinaryPayload,
                    range: start..out.len(),
                });
            }
        }
        ThriftVal::List(elem, items) | ThriftVal::Set(elem, items) => {
            let is_list = matches!(val, ThriftVal::List(..));
            let hdr_start = out.len();
            let en = elem_nibble(*elem, rng, policy);
            if is_list && items.is_empty() && rng.chance(policy.zero_empty_list_pct) {
                out.push(0x00);
                tokens.push(TokenSpan {
                    kind: TokenKind::ListHeader,
                    range: hdr_start..out.len(),
                });
            } else if items.len() < 15 && !rng.chance(policy.long_list_pct) {
                out.push(((items.len() as u8) << 4) | en);
                tokens.push(TokenSpan {
                    kind: TokenKind::ListHeader,
                    range: hdr_start..out.len(),
                });
            } else {
                out.push(0xf0 | en);
                tokens.push(TokenSpan {
                    kind: TokenKind::ListHeader,
                    range: hdr_start..out.len(),
                });
                push_varint(
                    out,
                    tokens,
                    TokenKind::LenVarint,
                    items.len() as u64,
                    policy.max_i32_varint_len,
                    rng,
                    policy,
                );
            }
            for item in items {
                emit_val_inner(out, tokens, item, rng, policy, depth + 1);
            }
        }
        ThriftVal::Map(k_elem, v_elem, pairs) => {
            push_varint(
                out,
                tokens,
                TokenKind::LenVarint,
                pairs.len() as u64,
                policy.max_i32_varint_len,
                rng,
                policy,
            );
            if !pairs.is_empty() {
                let start = out.len();
                let kn = elem_nibble(*k_elem, rng, policy);
                let vn = elem_nibble(*v_elem, rng, policy);
                out.push((kn << 4) | vn);
                tokens.push(TokenSpan {
                    kind: TokenKind::MapTypes,
                    range: start..out.len(),
                });
                for (k, v) in pairs {
                    emit_val_inner(out, tokens, k, rng, policy, depth + 1);
                    emit_val_inner(out, tokens, v, rng, policy, depth + 1);
                }
            }
        }
        ThriftVal::Struct(fields) => {
            emit_struct_inner(out, tokens, fields, rng, policy, depth);
        }
        ThriftVal::Uuid(u) => out.extend_from_slice(u),
        ThriftVal::Skipped(_) => panic!("cannot emit Skipped directly"),
    }
}

/// Applies targeted token-level mutation(s) to an `Emitted` buffer:
/// single-token corruption, truncation at a token boundary, lying lengths,
/// varint overflows, or multi-byte havoc (2..=8 edits).
pub(crate) fn mutate_tokens(emitted: &Emitted, rng: &mut DiffRng) -> Vec<u8> {
    let mut buf = emitted.bytes.clone();
    if buf.is_empty() || emitted.tokens.is_empty() {
        return buf;
    }

    match rng.below(10) {
        // Truncate right at or inside a token boundary (before end of struct).
        0..=1 => {
            let tok = rng.pick(&emitted.tokens);
            let cut = match rng.below(3) {
                0 => tok.range.start,
                1 => tok.range.end.saturating_sub(1),
                _ => rng.below(buf.len()),
            };
            buf.truncate(cut.min(buf.len()));
        }
        // Single targeted token edit.
        2..=6 => {
            let tok = rng.pick(&emitted.tokens);
            apply_token_edit(&mut buf, tok, rng);
        }
        // Multi-byte havoc (2..=8 combined token and raw byte mutations).
        _ => {
            let edits = rng.range_usize(2, 8);
            // Apply one token replacement first while original offsets hold.
            if rng.chance(70) {
                let tok = rng.pick(&emitted.tokens);
                apply_token_edit(&mut buf, tok, rng);
            }
            for _ in 1..edits {
                if buf.is_empty() {
                    buf.push(rng.next_u64() as u8);
                    continue;
                }
                match rng.below(6) {
                    0 => {
                        let i = rng.below(buf.len());
                        buf[i] ^= 1u8 << rng.below(8);
                    }
                    1 => {
                        let i = rng.below(buf.len());
                        buf[i] = *rng
                            .pick(&[0x00, 0x01, 0x02, 0x0e, 0x0f, 0x10, 0x7f, 0x80, 0xf0, 0xff]);
                    }
                    2 => {
                        let i = rng.below(buf.len());
                        buf.remove(i);
                    }
                    3 => {
                        let i = rng.below(buf.len() + 1);
                        buf.insert(i, rng.next_u64() as u8);
                    }
                    4 => {
                        // Flip MSB on a byte to alter varint length.
                        let i = rng.below(buf.len());
                        buf[i] ^= 0x80;
                    }
                    _ => {
                        // Splice a short sub-slice inside the buffer.
                        let src = rng.below(buf.len());
                        let len = rng.range_usize(1, 8.min(buf.len() - src));
                        let copy = buf[src..src + len].to_vec();
                        let dst = rng.below(buf.len() + 1);
                        buf.splice(dst..dst, copy);
                    }
                }
            }
        }
    }
    buf
}

fn replace_range(buf: &mut Vec<u8>, range: Range<usize>, replacement: &[u8]) {
    if range.end <= buf.len() {
        buf.splice(range, replacement.iter().copied());
    }
}

fn apply_token_edit(buf: &mut Vec<u8>, tok: &TokenSpan, rng: &mut DiffRng) {
    let range = tok.range.clone();
    if range.end > buf.len() || range.is_empty() {
        return;
    }
    match tok.kind {
        TokenKind::FieldHeader => {
            let b = buf[range.start];
            buf[range.start] = match rng.below(5) {
                0 => (b & 0xf0) | *rng.pick(&[0x00, 0x0e, 0x0f]), // invalid low nibble / non-zero stop
                1 => (b & 0xf0) | (rng.range_usize(1, 13) as u8), // wrong wire type
                2 => 0xf0 | (b & 0x0f),                           // max short delta
                3 => b & 0x0f,                                    // drop delta to long-header form
                _ => 0x00,                                        // premature stop
            };
        }
        TokenKind::FieldIdVarint | TokenKind::I16Varint => {
            let mut rep = Vec::new();
            match rng.below(5) {
                0 => emit_varint_padded(&mut rep, zigzag_u64(i64::from(i16::MAX) + 1), 1),
                1 => emit_varint_padded(&mut rep, zigzag_u64(i64::from(i16::MIN) - 1), 1),
                2 => rep.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00]), // 6B padded i16
                3 => {
                    rep.extend([0x80; 9]);
                    rep.push(*rng.pick(&[0x02, 0x80, 0xff]));
                }
                _ => {
                    buf[range.end - 1] |= 0x80; // extend varint into next byte
                    return;
                }
            }
            replace_range(buf, range, &rep);
        }
        TokenKind::I32Varint => {
            let mut rep = Vec::new();
            match rng.below(5) {
                0 => emit_varint_padded(&mut rep, zigzag_u64(i64::from(i32::MAX) + 1), 1),
                1 => emit_varint_padded(&mut rep, zigzag_u64(i64::from(i32::MIN) - 1), 1),
                2 => rep.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00]), // 6B padded i32
                3 => {
                    rep.extend([0xff; 9]);
                    rep.push(*rng.pick(&[0x02, 0x03, 0x80]));
                }
                _ => {
                    buf[range.end - 1] |= 0x80;
                    return;
                }
            }
            replace_range(buf, range, &rep);
        }
        TokenKind::I64Varint => {
            let mut rep = Vec::new();
            match rng.below(4) {
                0 => {
                    rep.extend([0xff; 9]);
                    rep.push(*rng.pick(&[0x01, 0x02, 0x7f, 0x80]));
                }
                1 => {
                    rep.extend([0x80; 10]);
                    rep.push(0x00); // 11-byte varint
                }
                2 => {
                    buf[range.end - 1] |= 0x80;
                    return;
                }
                _ => {
                    let i = rng.range_usize(range.start, range.end - 1);
                    buf[i] ^= 0x80;
                    return;
                }
            }
            replace_range(buf, range, &rep);
        }
        TokenKind::LenVarint => {
            let rem = (buf.len() - range.end) as u64;
            let lying = match rng.below(6) {
                0 => rem.saturating_add(1),
                1 => i32::MAX as u64,
                2 => (i32::MAX as u64) + 1,
                3 => u64::from(u32::MAX),
                4 => u64::MAX,
                _ => {
                    let mut ovf = vec![0x80; 9];
                    ovf.push(0x02);
                    replace_range(buf, range, &ovf);
                    return;
                }
            };
            let mut rep = Vec::new();
            emit_varint_padded(&mut rep, lying, 1);
            replace_range(buf, range, &rep);
        }
        TokenKind::ListHeader => {
            let b = buf[range.start];
            match rng.below(4) {
                0 => buf[range.start] = (b & 0xf0) | *rng.pick(&[0x00, 0x0e, 0x0f]),
                1 => buf[range.start] = 0x00, // fastparquet empty list
                2 => buf[range.start] = 0xe0 | (b & 0x0f), // claim 14 elements
                _ => {
                    let mut rep = vec![0xf0 | (b & 0x0f)];
                    let lying = *rng.pick(&[
                        15u64,
                        (buf.len() as u64) + 1,
                        i32::MAX as u64,
                        (i32::MAX as u64) + 1,
                    ]);
                    emit_varint_padded(&mut rep, lying, 1);
                    replace_range(buf, range, &rep);
                }
            }
        }
        TokenKind::MapTypes => {
            let b = buf[range.start];
            let bad = *rng.pick(&[0x00, 0x0e, 0x0f]);
            buf[range.start] = if rng.chance(50) {
                (bad << 4) | (b & 0x0f)
            } else {
                (b & 0xf0) | bad
            };
        }
        TokenKind::BoolElem => {
            buf[range.start] = *rng.pick(&[0x00, 0x01, 0x02, 0x03, 0x80, 0xff]);
        }
        TokenKind::BinaryPayload => {
            // Mutate payload bytes (useful for `Template::matches` invariance & UTF-8).
            let i = rng.range_usize(range.start, range.end - 1);
            buf[i] = *rng.pick(&[0x00, 0x80, 0xfe, 0xff, buf[i] ^ 0x01]);
        }
        TokenKind::Stop => match rng.below(3) {
            0 => {
                buf.remove(range.start);
            }
            1 => buf[range.start] = *rng.pick(&[0x01, 0x10, 0x15, 0x1c, 0xff]),
            _ => buf.insert(range.start, 0x00),
        },
    }
}

/// Corrupts a UTF-8 string with classic invalid UTF-8 byte sequences.
pub(crate) fn mutate_utf8(s: &str, rng: &mut DiffRng) -> Vec<u8> {
    const BAD_SEQS: &[&[u8]] = &[
        &[0x80],                   // stray continuation
        &[0xc0, 0xaf],             // overlong '/'
        &[0xe0, 0x80, 0xaf],       // 3B overlong
        &[0xed, 0xa0, 0x80],       // UTF-16 high surrogate U+D800
        &[0xed, 0xbf, 0xbf],       // UTF-16 low surrogate U+DFFF
        &[0xf4, 0x90, 0x80, 0x80], // U+110000 (past Unicode max)
        &[0xe2, 0x82],             // truncated 3B sequence
        &[0xf0, 0x9f, 0x98],       // truncated 4B sequence
        &[0xfe],
        &[0xff],
    ];
    let mut out = s.as_bytes().to_vec();
    let seq = *rng.pick(BAD_SEQS);
    let pos = rng.below(out.len() + 1);
    out.splice(pos..pos, seq.iter().copied());
    out
}

/// Depth budget matching `MAX_SKIP_DEPTH` for recursive test helpers.
pub(crate) const TEST_DEPTH: u8 = MAX_SKIP_DEPTH;
