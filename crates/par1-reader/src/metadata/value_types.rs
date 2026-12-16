//! Column value-type classification (float and decimal columns) re-exported
//! from [`crate::stat_bounds`].

#[cfg(test)]
use par1_format::F16;

pub(crate) use crate::stat_bounds::{is_decimal_column, is_float_column};

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn every_binary16_pattern_matches_reference() {
        let mut actual: Vec<_> = (0..=u16::MAX).map(F16::from_bits).collect();
        let mut expected: Vec<_> = (0..=u16::MAX).map(f16::from_bits).collect();
        for (&native, &reference) in actual.iter().zip(&expected) {
            assert_eq!(native.is_nan(), reference.is_nan());
            let (widened, target) = (native.to_f64(), reference.to_f64());
            if target.is_nan() {
                assert!(widened.is_nan());
            } else {
                assert_eq!(widened.to_bits(), target.to_bits());
                assert_eq!(F16::from_f64(target).to_bits(), reference.to_bits());
            }
            for bits in [
                0,
                0x8000,
                0x7c00,
                0xfc00,
                0x7e01,
                native.to_bits(),
                native.to_bits() ^ 1,
                !native.to_bits(),
            ] {
                let other = F16::from_bits(bits);
                let other_ref = f16::from_bits(bits);
                assert_eq!(native == other, reference == other_ref);
                assert_eq!(
                    native.partial_cmp(&other),
                    reference.partial_cmp(&other_ref)
                );
            }
        }
        actual.sort_unstable_by(F16::total_cmp);
        expected.sort_unstable_by(f16::total_cmp);
        assert!(
            actual
                .into_iter()
                .map(F16::to_bits)
                .eq(expected.into_iter().map(f16::to_bits))
        );
    }

    #[test]
    fn rounds_at_every_binary16_midpoint() {
        for lower in 0..F16::INFINITY.to_bits() {
            let upper = lower + 1;
            let a = f16::from_bits(lower).to_f64();
            let b = if upper == F16::INFINITY.to_bits() {
                65_536.0
            } else {
                f16::from_bits(upper).to_f64()
            };
            let mid = f64::midpoint(a, b);
            let tie = f16::from_f64(mid).to_bits();
            assert_eq!(tie, if lower & 1 == 0 { lower } else { upper });
            for (x, expected) in [(mid.next_down(), lower), (mid, tie), (mid.next_up(), upper)] {
                assert_eq!(F16::from_f64(x).to_bits(), expected);
                assert_eq!(F16::from_f64(-x).to_bits(), expected | 0x8000);
            }
        }
        assert!(F16::from_f64(f64::from_bits(0x7ff0_0000_0000_0001)).is_nan());
    }
}
