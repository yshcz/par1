//! LSB-first bit packing of `u32` values, as used by Parquet's bit-packed runs.

/// The low `n` bits set, all 64 if `n >= 64`.
#[inline(always)]
pub fn low_bits(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Expands `$body` once for each `$i` in `0..32`, so that every index is a constant.
macro_rules! unroll32 {
    ($i:ident => $body:block) => {
        unroll32!(@ $i $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31)
    };
    (@ $i:ident $body:block; $($n:literal)*) => {
        $({
            let $i: usize = $n;
            $body
        })*
    };
}

/// Packs 32 values of `W` bits each into the first `4 * W` bytes of `out`, LSB first.
///
/// Bits of a value above `W` corrupt its neighbours, so values must fit in `W` bits.
#[inline(always)]
pub fn pack32<const W: usize>(input: &[u32; 32], out: &mut [u8]) {
    if W == 0 {
        return;
    }

    let out = &mut out[..4 * W];
    let mut words = [0u32; W];
    unroll32!(i => {
        let bit = i * W;
        let (w, s) = (bit / 32, bit % 32);
        words[w] |= input[i] << s;

        if s + W > 32 {
            words[w + 1] |= input[i] >> (32 - s);
        }
    });

    for (c, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *c = w.to_le_bytes();
    }
}

/// Packs `values` into `values.len().div_ceil(8) * W` bytes at the start of `out`,
/// padding the last group of 8 values with zeros.
#[inline(always)]
pub fn pack<const W: usize>(values: &[u32], out: &mut [u8]) {
    let (chunks, rem) = values.as_chunks::<32>();
    let mut o = 0;
    for c in chunks {
        pack32::<W>(c, &mut out[o..]);
        o += 4 * W;
    }

    if !rem.is_empty() {
        let mut buf = [0u32; 32];
        buf[..rem.len()].copy_from_slice(rem);
        let mut tmp = [0u8; 128];
        pack32::<W>(&buf, &mut tmp);
        let bytes = rem.len().div_ceil(8) * W;
        out[o..o + bytes].copy_from_slice(&tmp[..bytes]);
    }
}
