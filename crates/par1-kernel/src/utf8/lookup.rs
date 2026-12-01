//! Shared RFC 3629 byte-pair tables for the Keiser–Lemire lookup method.
//!
//! See *Validating UTF-8 In Less Than One Instruction Per Byte*,
//! <https://arxiv.org/abs/2010.03090>.

const MISSING_CONT: u8 = 1 << 0; // C0..FF followed by a non-continuation
const UNEXPECTED_CONT: u8 = 1 << 1; // ASCII followed by a continuation
const OVERLONG_2: u8 = 1 << 2; // C0..C1 followed by a continuation
const OVERLONG_3: u8 = 1 << 3; // E0 followed by 80..9F
const SURROGATE: u8 = 1 << 4; // ED followed by A0..BF
const HIGH_F_SECOND: u8 = 1 << 5; // F4..FF followed by 90..BF
const LOW_F_SECOND: u8 = 1 << 6; // F0 or F5..FF followed by 80..8F

/// Two adjacent continuations; the current byte must be third or fourth.
pub(super) const TWO_CONTS: u8 = 0x80;

// The intersection of the three nibble projections sets a bit only when
// all three nibbles match the rule. The current byte's low nibble is
// irrelevant to these rules.
const fn pair_tables() -> [[u8; 16]; 3] {
    let mut tables = [[0; 16]; 3];
    let mut n = 0;
    while n < 16 {
        tables[0][n] = match n {
            0..=7 => UNEXPECTED_CONT,
            8..=11 => TWO_CONTS,
            12 => MISSING_CONT | OVERLONG_2,
            13 => MISSING_CONT,
            14 => MISSING_CONT | OVERLONG_3 | SURROGATE,
            _ => MISSING_CONT | HIGH_F_SECOND | LOW_F_SECOND,
        };
        tables[1][n] = MISSING_CONT
            | UNEXPECTED_CONT
            | TWO_CONTS
            | match n {
                0 => OVERLONG_2 | OVERLONG_3 | LOW_F_SECOND,
                1 => OVERLONG_2,
                2..=3 => 0,
                4 => HIGH_F_SECOND,
                13 => HIGH_F_SECOND | LOW_F_SECOND | SURROGATE,
                _ => HIGH_F_SECOND | LOW_F_SECOND,
            };
        let cont = UNEXPECTED_CONT | TWO_CONTS | OVERLONG_2;
        tables[2][n] = match n {
            8 => cont | OVERLONG_3 | LOW_F_SECOND,
            9 => cont | OVERLONG_3 | HIGH_F_SECOND,
            10..=11 => cont | SURROGATE | HIGH_F_SECOND,
            _ => MISSING_CONT,
        };
        n += 1;
    }
    tables
}

const TABLES: [[u8; 16]; 3] = pair_tables();

pub(super) const PREV_HIGH: [u8; 16] = TABLES[0];
pub(super) const PREV_LOW: [u8; 16] = TABLES[1];
pub(super) const CURR_HIGH: [u8; 16] = TABLES[2];
