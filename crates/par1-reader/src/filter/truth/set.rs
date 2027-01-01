//! Three-valued Kleene truth-value sets (`{T, F, U}`) for sound metadata
//! pruning of compound [`FilterExpr`](par1_ir::FilterExpr) trees.

use std::fmt;

/// Exact constant three-valued result proven for every row in a unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TruthConst {
    True,
    False,
    Unknown,
}

impl TruthConst {
    #[inline]
    pub(crate) const fn into_literal(self) -> Option<bool> {
        match self {
            Self::True => Some(true),
            Self::False => Some(false),
            Self::Unknown => None,
        }
    }
}

/// Non-empty upper-bound set of SQL three-valued truth outcomes (`{T, F, U}`)
/// that a filter expression may produce on rows of a row group or page.
///
/// Every bit represents whether that truth value is *possible* (not a proof
/// that it actually occurs):
/// - bit 0 (`0b001`): `TRUE`
/// - bit 1 (`0b010`): `FALSE`
/// - bit 2 (`0b100`): `UNKNOWN` (`NULL`)
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TruthSet(u8);

impl TruthSet {
    /// Definitely `TRUE` (`{T}`).
    pub(crate) const TRUE: Self = Self(0b001);
    /// Definitely `FALSE` (`{F}`).
    pub(crate) const FALSE: Self = Self(0b010);
    /// Definitely `UNKNOWN` (`{U}`).
    pub(crate) const UNKNOWN: Self = Self(0b100);
    /// Either `TRUE` or `FALSE` (`{T, F}`), never `UNKNOWN`.
    pub(crate) const TRUE_OR_FALSE: Self = Self(0b011);
    /// Either `TRUE` or `UNKNOWN` (`{T, U}`), never `FALSE`.
    #[cfg(test)]
    pub(crate) const TRUE_OR_UNKNOWN: Self = Self(0b101);
    /// Either `FALSE` or `UNKNOWN` (`{F, U}`), never `TRUE`.
    #[cfg(test)]
    pub(crate) const FALSE_OR_UNKNOWN: Self = Self(0b110);
    /// Any three-valued outcome (`{T, F, U}`).
    pub(crate) const ALL: Self = Self(0b111);

    /// Constructs a truth set from explicit boolean possibility flags.
    ///
    /// Falls back to [`Self::ALL`] if all three flags are `false`.
    #[inline]
    pub(crate) const fn from_flags(
        can_be_true: bool,
        can_be_false: bool,
        can_be_unknown: bool,
    ) -> Self {
        let bits =
            (can_be_true as u8) | ((can_be_false as u8) << 1) | ((can_be_unknown as u8) << 2);
        if bits == 0 { Self::ALL } else { Self(bits) }
    }

    /// Singleton set for a constant SQL three-valued literal.
    #[inline]
    pub(crate) const fn from_literal(value: Option<bool>) -> Self {
        match value {
            Some(true) => Self::TRUE,
            Some(false) => Self::FALSE,
            None => Self::UNKNOWN,
        }
    }

    /// Whether `TRUE` is in this set.
    #[inline]
    pub(crate) const fn may_be_true(self) -> bool {
        (self.0 & 0b001) != 0
    }

    /// Whether `FALSE` is in this set.
    #[inline]
    pub(crate) const fn may_be_false(self) -> bool {
        (self.0 & 0b010) != 0
    }

    /// Whether `UNKNOWN` is in this set.
    #[inline]
    pub(crate) const fn may_be_unknown(self) -> bool {
        (self.0 & 0b100) != 0
    }

    /// Whether every row is proven `TRUE` (`{T}`).
    #[inline]
    pub(crate) const fn is_definitely_true(self) -> bool {
        self.0 == Self::TRUE.0
    }

    /// Returns the exact constant value iff this set is a singleton (`{T}`, `{F}`, or `{U}`).
    #[inline]
    pub(crate) const fn as_constant(self) -> Option<TruthConst> {
        match self.0 {
            0b001 => Some(TruthConst::True),
            0b010 => Some(TruthConst::False),
            0b100 => Some(TruthConst::Unknown),
            _ => None,
        }
    }

    /// Removes `TRUE` from this set (e.g. after a Bloom miss proves no non-null
    /// value matches), returning `None` only if the result would be empty.
    #[inline]
    pub(crate) const fn without_true(self) -> Option<Self> {
        let bits = self.0 & !0b001;
        if bits == 0 { None } else { Some(Self(bits)) }
    }

    /// Kleene three-valued negation (`NOT`): swaps `T` and `F`, preserves `U`.
    #[inline]
    pub(crate) const fn not(self) -> Self {
        let t = (self.0 & 0b010) >> 1;
        let f = (self.0 & 0b001) << 1;
        let u = self.0 & 0b100;
        Self(t | f | u)
    }

    /// Kleene three-valued conjunction (`AND`) over all pairs `(a, b)` with
    /// `a ∈ self` and `b ∈ rhs`.
    #[inline]
    pub(crate) const fn and(self, rhs: Self) -> Self {
        let mut out = 0u8;
        if self.may_be_true() && rhs.may_be_true() {
            out |= 0b001;
        }
        if self.may_be_false() || rhs.may_be_false() {
            out |= 0b010;
        }
        if (self.may_be_unknown() && (rhs.may_be_true() || rhs.may_be_unknown()))
            || (rhs.may_be_unknown() && (self.may_be_true() || self.may_be_unknown()))
        {
            out |= 0b100;
        }
        Self(out)
    }

    /// Kleene three-valued disjunction (`OR`) over all pairs `(a, b)` with
    /// `a ∈ self` and `b ∈ rhs`.
    #[inline]
    pub(crate) const fn or(self, rhs: Self) -> Self {
        let mut out = 0u8;
        if self.may_be_true() || rhs.may_be_true() {
            out |= 0b001;
        }
        if self.may_be_false() && rhs.may_be_false() {
            out |= 0b010;
        }
        if (self.may_be_unknown() && (rhs.may_be_false() || rhs.may_be_unknown()))
            || (rhs.may_be_unknown() && (self.may_be_false() || self.may_be_unknown()))
        {
            out |= 0b100;
        }
        Self(out)
    }
}

impl fmt::Debug for TruthSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        let mut first = true;
        for (cond, ch) in [
            (self.may_be_true(), "T"),
            (self.may_be_false(), "F"),
            (self.may_be_unknown(), "U"),
        ] {
            if cond {
                if !first {
                    f.write_str(",")?;
                }
                f.write_str(ch)?;
                first = false;
            }
        }
        f.write_str("}")
    }
}

#[cfg(test)]
mod tests {
    use super::TruthSet;

    fn kleene_and(a: Option<bool>, b: Option<bool>) -> Option<bool> {
        match (a, b) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }
    }

    fn kleene_or(a: Option<bool>, b: Option<bool>) -> Option<bool> {
        match (a, b) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        }
    }

    fn elements(set: TruthSet) -> Vec<Option<bool>> {
        let mut out = Vec::new();
        if set.may_be_true() {
            out.push(Some(true));
        }
        if set.may_be_false() {
            out.push(Some(false));
        }
        if set.may_be_unknown() {
            out.push(None);
        }
        out
    }

    fn from_elements(vals: impl IntoIterator<Item = Option<bool>>) -> TruthSet {
        let (mut t, mut f, mut u) = (false, false, false);
        for v in vals {
            match v {
                Some(true) => t = true,
                Some(false) => f = true,
                None => u = true,
            }
        }
        TruthSet::from_flags(t, f, u)
    }

    #[test]
    fn exhaustive_kleene_algebra_matches_pointwise_truth_tables() {
        let all_sets: [TruthSet; 7] = [
            TruthSet::TRUE,
            TruthSet::FALSE,
            TruthSet::UNKNOWN,
            TruthSet::TRUE_OR_FALSE,
            TruthSet::TRUE_OR_UNKNOWN,
            TruthSet::FALSE_OR_UNKNOWN,
            TruthSet::ALL,
        ];

        // All 7 NOT entries.
        for a in all_sets {
            let expected = from_elements(elements(a).into_iter().map(|v| v.map(|b| !b)));
            assert_eq!(a.not(), expected, "NOT({a:?})");
            assert_eq!(a.not().not(), a, "NOT(NOT({a:?}))");
        }

        // All 49 AND and 49 OR pairs.
        for a in all_sets {
            for b in all_sets {
                let ea = elements(a);
                let eb = elements(b);

                let expected_and = from_elements(
                    ea.iter()
                        .flat_map(|&x| eb.iter().map(move |&y| kleene_and(x, y))),
                );
                assert_eq!(a.and(b), expected_and, "{a:?} AND {b:?}");

                let expected_or = from_elements(
                    ea.iter()
                        .flat_map(|&x| eb.iter().map(move |&y| kleene_or(x, y))),
                );
                assert_eq!(a.or(b), expected_or, "{a:?} OR {b:?}");
            }
        }
    }
}
