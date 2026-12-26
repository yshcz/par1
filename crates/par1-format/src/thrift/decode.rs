//! Decoding from a byte slice.

use super::{ElementType, FieldType, ThriftError, ThriftResult};

/// How deeply [`Decoder::skip`] follows nested structs, lists, sets and maps.
pub const MAX_SKIP_DEPTH: u8 = 64;

/// The header of a struct field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldHeader {
    /// The field type.
    pub ty: FieldType,
    /// The field id.
    pub id: i16,
}

impl FieldHeader {
    const STOP: Self = Self {
        ty: FieldType::Stop,
        id: 0,
    };

    /// Whether this is the end of the struct.
    #[inline]
    pub(super) fn is_stop(self) -> bool {
        self.ty == FieldType::Stop
    }

    /// The value of a `bool` field, which is in its type.
    #[inline]
    pub fn bool(self) -> ThriftResult<bool> {
        match self.ty {
            FieldType::BooleanTrue => Ok(true),
            FieldType::BooleanFalse => Ok(false),
            found => Err(ThriftError::UnexpectedFieldType { id: self.id, found }),
        }
    }
}

/// The fields of a struct as they are read: [`Decoder::next_field`], and an
/// error for a field id from 0 to 63 (every field this crate reads) that
/// occurs a second time.
#[derive(Default)]
pub(crate) struct Fields {
    last: i16,
    seen: u64,
}

impl Fields {
    /// The next field, `None` at the end of the struct.
    #[inline]
    pub(crate) fn next(&mut self, r: &mut Decoder<'_>) -> ThriftResult<Option<FieldHeader>> {
        let Some(f) = r.next_field(&mut self.last)? else {
            return Ok(None);
        };
        if let Ok(id @ 0..64) = u8::try_from(f.id) {
            let bit = 1 << id;
            if self.seen & bit != 0 {
                return Err(ThriftError::Invalid("a field occurs twice in a struct"));
            }
            self.seen |= bit;
        }
        Ok(Some(f))
    }
}

/// Fails with [`ThriftError::MissingField`] of the first of `names` whose
/// bit is not set in `seen`: bit `i` stands for `names[i]`.
#[inline]
pub(crate) fn require<const N: usize>(seen: u8, names: &[&'static str; N]) -> ThriftResult<()> {
    let all: u8 = const {
        assert!(N <= 8, "a u8 holds the bits of at most 8 required fields");
        if N == 8 { u8::MAX } else { (1 << N) - 1 }
    };
    if seen & all == all {
        return Ok(());
    }
    missing(seen, names)
}

#[cold]
#[inline(never)]
fn missing(seen: u8, names: &[&'static str]) -> ThriftResult<()> {
    for (bit, &name) in (0..u8::BITS).zip(names) {
        if seen & (1 << bit) == 0 {
            return Err(ThriftError::MissingField(name));
        }
    }
    Ok(())
}

/// The header of a list or set. Its length is at most what the remaining
/// input can hold, so it is safe to reserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListHeader {
    /// The element type. An empty list written as a single `0x00` byte, as
    /// fastparquet writes it, reports [`ElementType::Byte`].
    pub elem: ElementType,
    /// The number of elements.
    pub len: usize,
}

impl ListHeader {
    /// The length, or an error if the list is not empty and its elements are
    /// not of type `elem`.
    #[inline]
    pub fn expect(self, elem: ElementType) -> ThriftResult<usize> {
        if self.elem == elem || self.len == 0 {
            Ok(self.len)
        } else {
            Err(ThriftError::UnexpectedElementType(self.elem))
        }
    }
}

/// A cursor that decodes Thrift values from a byte slice. Binaries and
/// strings borrow from the slice. After an error the position is
/// unspecified.
#[derive(Debug, Clone)]
pub struct Decoder<'a> {
    buf: &'a [u8],
}

impl<'a> Decoder<'a> {
    /// Starts reading at the beginning of `buf`.
    #[inline]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    /// The number of bytes not read yet.
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.buf.len()
    }

    /// The bytes not read yet.
    #[inline]
    pub const fn as_slice(&self) -> &'a [u8] {
        self.buf
    }

    #[inline]
    pub(crate) fn byte(&mut self) -> ThriftResult<u8> {
        self.byte_opt().ok_or(ThriftError::Eof)
    }

    /// Reads one byte, returning `None` at EOF without constructing a
    /// `ThriftError` on speculative fast paths.
    #[inline(always)]
    pub(crate) fn byte_opt(&mut self) -> Option<u8> {
        let (&b, rest) = self.buf.split_first()?;
        self.buf = rest;
        Some(b)
    }

    #[inline]
    pub(crate) fn take(&mut self, n: usize) -> ThriftResult<&'a [u8]> {
        let (head, rest) = self.buf.split_at_checked(n).ok_or(ThriftError::Eof)?;
        self.buf = rest;
        Ok(head)
    }

    /// Reads the header of the next struct field; `last_id` is the id of the
    /// previous field of the same struct, 0 for the first.
    #[inline]
    pub(super) fn field_header(&mut self, last_id: i16) -> ThriftResult<FieldHeader> {
        let b = self.byte()?;
        let ty = b & 0x0f;
        if ty == 0 {
            return Ok(FieldHeader::STOP);
        }

        let ty = FieldType::from_nibble(ty).ok_or(ThriftError::InvalidFieldType(ty))?;

        let delta = b >> 4;
        let id = if delta != 0 {
            last_id
                .checked_add(i16::from(delta))
                .ok_or(ThriftError::FieldIdOverflow)?
        } else {
            self.long_field_id()?
        };

        Ok(FieldHeader { ty, id })
    }

    #[cold]
    #[inline(never)]
    fn long_field_id(&mut self) -> ThriftResult<i16> {
        self.i16()
    }

    /// Reads the header of the next struct field and tracks the field id in
    /// `last_id`. `None` at the end of the struct.
    #[inline]
    pub fn next_field(&mut self, last_id: &mut i16) -> ThriftResult<Option<FieldHeader>> {
        let field = self.field_header(*last_id)?;
        if field.is_stop() {
            return Ok(None);
        }
        *last_id = field.id;
        Ok(Some(field))
    }

    /// Reads an unsigned varint of at most 10 bytes.
    #[inline(always)]
    pub fn varint(&mut self) -> ThriftResult<u64> {
        let b = self.byte()?;
        if b < 0x80 {
            Ok(u64::from(b))
        } else {
            self.long_varint(b)
        }
    }

    /// Reads an unsigned varint, inlining the 1..=5-byte path (`< 2^35`,
    /// covering all canonical `i32`s and offsets up to 16 GiB) so predictable
    /// field lengths speculate without a cross-field data dependency.
    #[inline(always)]
    pub(crate) fn varint_inline(&mut self) -> ThriftResult<u64> {
        let b0 = self.byte()?;
        if b0 < 0x80 {
            return Ok(u64::from(b0));
        }

        if let Some(rest) = self.buf.first_chunk::<4>() {
            let mut v = u64::from(b0 & 0x7f);
            let b1 = rest[0];

            v |= u64::from(b1 & 0x7f) << 7;

            if b1 < 0x80 {
                self.buf = &self.buf[1..];
                return Ok(v);
            }

            let b2 = rest[1];

            v |= u64::from(b2 & 0x7f) << 14;

            if b2 < 0x80 {
                self.buf = &self.buf[2..];
                return Ok(v);
            }

            let b3 = rest[2];

            v |= u64::from(b3 & 0x7f) << 21;

            if b3 < 0x80 {
                self.buf = &self.buf[3..];
                return Ok(v);
            }

            let b4 = rest[3];

            v |= u64::from(b4 & 0x7f) << 28;

            if b4 < 0x80 {
                self.buf = &self.buf[4..];
                return Ok(v);
            }

            self.buf = &self.buf[4..];

            return self.finish_varint_from(v, 35);
        }

        self.finish_varint_from(u64::from(b0 & 0x7f), 7)
    }

    #[inline(never)]
    fn long_varint(&mut self, first: u8) -> ThriftResult<u64> {
        if let Some(&chunk) = self.buf.first_chunk::<8>() {
            let word = u64::from_le_bytes(chunk);
            let term = (!word) & 0x8080_8080_8080_8080;
            if term != 0 {
                let len = (term.trailing_zeros() >> 3) as usize + 1;
                self.buf = &self.buf[len..];

                return Ok(u64::from(first & 0x7f) | (decode_varint_le8(word, term) << 7));
            }
        }

        self.finish_varint_from(u64::from(first & 0x7f), 7)
    }

    #[cold]
    #[inline(never)]
    fn finish_varint_from(&mut self, mut v: u64, mut shift: u32) -> ThriftResult<u64> {
        loop {
            let b = self.byte()?;

            // The tenth byte holds the 64th bit and nothing else.
            if shift == 63 && b > 1 {
                return Err(ThriftError::VarintOverflow);
            }

            v |= u64::from(b & 0x7f) << shift;

            if b < 0x80 {
                return Ok(v);
            }

            shift += 7;
        }
    }

    /// Skips an unsigned varint of at most 10 bytes without assembling its value.
    #[inline(never)]
    pub(crate) fn skip_varint(&mut self) -> ThriftResult<()> {
        let b0 = self.byte()?;
        if b0 < 0x80 {
            return Ok(());
        }

        if let Some(&chunk) = self.buf.first_chunk::<8>() {
            if chunk[0] < 0x80 {
                self.buf = &self.buf[1..];
                return Ok(());
            }

            if chunk[1] < 0x80 {
                self.buf = &self.buf[2..];
                return Ok(());
            }

            if chunk[2] < 0x80 {
                self.buf = &self.buf[3..];
                return Ok(());
            }

            if chunk[3] < 0x80 {
                self.buf = &self.buf[4..];
                return Ok(());
            }

            let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let term = (!hi) & 0x8080_8080;
            if term != 0 {
                let len = 5 + (term.trailing_zeros() >> 3) as usize;
                self.buf = &self.buf[len..];
                return Ok(());
            }

            self.buf = &self.buf[8..];

            return self.finish_varint_from(0, 63).map(drop);
        }

        self.finish_varint_from(0, 7).map(drop)
    }

    /// Skips `len` unsigned varints, validating EOF and the 10-byte limit.
    #[inline(never)]
    pub(crate) fn skip_varints(&mut self, mut len: usize) -> ThriftResult<()> {
        let mut buf = self.buf;
        while len >= 8
            && let Some(chunk) = buf.first_chunk::<8>()
            && u64::from_ne_bytes(*chunk) & 0x8080_8080_8080_8080 == 0
        {
            buf = &buf[8..];
            len -= 8;
        }

        while len > 0 {
            let Some((&b0, rest)) = buf.split_first() else {
                self.buf = buf;
                return Err(ThriftError::Eof);
            };

            if b0 < 0x80 {
                buf = rest;
                len -= 1;
                continue;
            }

            if let Some(tail) = rest.first_chunk::<4>() {
                if tail[0] < 0x80 {
                    buf = &rest[1..];
                    len -= 1;
                    continue;
                }

                if tail[1] < 0x80 {
                    buf = &rest[2..];
                    len -= 1;
                    continue;
                }

                if tail[2] < 0x80 {
                    buf = &rest[3..];
                    len -= 1;
                    continue;
                }

                if tail[3] < 0x80 {
                    buf = &rest[4..];
                    len -= 1;
                    continue;
                }
                self.buf = &rest[4..];
                self.finish_varint_from(0, 35)?;
                buf = self.buf;
                len -= 1;
                continue;
            }
            self.buf = rest;
            self.finish_varint_from(0, 7)?;
            buf = self.buf;
            len -= 1;
        }
        self.buf = buf;
        Ok(())
    }

    /// Reads an unsigned varint, inlining the 1..=5-byte path (`< 2^35`) and
    /// returning `Option` so speculative fast paths avoid packing a 24-byte
    /// `ThriftResult` across every field branch.
    #[inline(always)]
    pub(crate) fn varint_opt(&mut self) -> Option<u64> {
        let (&b0, rest) = self.buf.split_first()?;
        if b0 < 0x80 {
            self.buf = rest;
            return Some(u64::from(b0));
        }

        if let Some(tail) = rest.first_chunk::<4>() {
            let mut v = u64::from(b0 & 0x7f);

            let b1 = tail[0];
            v |= u64::from(b1 & 0x7f) << 7;

            if b1 < 0x80 {
                self.buf = &rest[1..];
                return Some(v);
            }

            let b2 = tail[1];
            v |= u64::from(b2 & 0x7f) << 14;

            if b2 < 0x80 {
                self.buf = &rest[2..];
                return Some(v);
            }

            let b3 = tail[2];
            v |= u64::from(b3 & 0x7f) << 21;

            if b3 < 0x80 {
                self.buf = &rest[3..];
                return Some(v);
            }

            let b4 = tail[3];
            v |= u64::from(b4 & 0x7f) << 28;

            if b4 < 0x80 {
                self.buf = &rest[4..];
                return Some(v);
            }

            self.buf = &rest[4..];
            return self.finish_varint_from(v, 35).ok();
        }

        self.buf = rest;
        self.finish_varint_from(u64::from(b0 & 0x7f), 7).ok()
    }

    /// Skips an unsigned varint, returning `None` on EOF or overflow without
    /// packing `ThriftResult`.
    ///
    /// Takes slices by value on the cold 10-byte / short-tail path so callers
    /// keeping a local `Decoder` never have its address escape into a call,
    /// and checks 1..=5 byte lengths with direct branches so the CPU can
    /// speculate the next field's offset instead of serializing on
    /// `trailing_zeros`. Bytes 6..=9 stay inline and branchless.
    #[inline(always)]
    pub(crate) fn skip_varint_opt(&mut self) -> Option<()> {
        let (&b0, rest) = self.buf.split_first()?;
        if b0 < 0x80 {
            self.buf = rest;
            return Some(());
        }

        if let Some(&chunk) = rest.first_chunk::<8>() {
            if chunk[0] < 0x80 {
                self.buf = &rest[1..];
                return Some(());
            }

            if chunk[1] < 0x80 {
                self.buf = &rest[2..];
                return Some(());
            }

            if chunk[2] < 0x80 {
                self.buf = &rest[3..];
                return Some(());
            }

            if chunk[3] < 0x80 {
                self.buf = &rest[4..];
                return Some(());
            }

            let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let term = (!hi) & 0x8080_8080;
            if term != 0 {
                let len = 5 + (term.trailing_zeros() >> 3) as usize;
                self.buf = &rest[len..];
                return Some(());
            }

            self.buf = finish_skip_varint(&rest[8..], 9)?;
            return Some(());
        }

        self.buf = finish_skip_varint(rest, 1)?;
        Some(())
    }

    #[inline(always)]
    pub(crate) fn i32_opt(&mut self) -> Option<i32> {
        let v = self.varint_opt()?;
        u32::try_from(v).ok().map(|_| Self::zigzag(v) as i32)
    }

    #[inline(always)]
    pub(crate) fn i64_opt(&mut self) -> Option<i64> {
        Some(Self::zigzag(self.varint_opt()?))
    }

    #[inline(always)]
    pub(crate) fn double_opt(&mut self) -> Option<f64> {
        let (bytes, rest) = self.buf.split_first_chunk::<8>()?;
        self.buf = rest;
        Some(f64::from_le_bytes(*bytes))
    }

    #[inline(always)]
    pub(crate) fn skip_bytes_opt(&mut self, n: usize) -> Option<()> {
        let (_, rest) = self.buf.split_at_checked(n)?;
        self.buf = rest;
        Some(())
    }

    #[inline(always)]
    pub(crate) fn binary_opt(&mut self) -> Option<&'a [u8]> {
        let (&b0, rest) = self.buf.split_first()?;
        let (len, payload) = if b0 < 0x80 {
            (usize::from(b0), rest)
        } else {
            let (&b1, rest1) = rest.split_first()?;
            if b1 < 0x80 {
                (usize::from(b0 & 0x7f) | (usize::from(b1) << 7), rest1)
            } else {
                let (v, tail) = long_varint_slice(rest, b0)?;
                (usize::try_from(v).ok()?, tail)
            }
        };
        let (head, tail) = payload.split_at_checked(len)?;
        self.buf = tail;
        Some(head)
    }

    /// Appends `len` zigzag-encoded `i64` varints to `out`, batching runs of 8
    /// single-byte values and keeping the slice cursor in registers without
    /// packing `ThriftResult` per item.
    #[inline(never)]
    pub(crate) fn read_i64s_into(&mut self, out: &mut Vec<i64>, len: usize) -> ThriftResult<()> {
        out.reserve(len);
        let mut buf = self.buf;
        let mut i = 0;
        while len - i >= 8
            && let Some(chunk) = buf.first_chunk::<8>()
            && u64::from_ne_bytes(*chunk) & 0x8080_8080_8080_8080 == 0
        {
            let vals = chunk.map(|b| Self::zigzag(u64::from(b)));
            out.extend_from_slice(&vals);
            buf = &buf[8..];
            i += 8;
        }
        while i < len {
            let Some((&b0, rest)) = buf.split_first() else {
                self.buf = buf;
                return Err(ThriftError::Eof);
            };
            if b0 < 0x80 {
                buf = rest;
                out.push(Self::zigzag(u64::from(b0)));
                i += 1;
                continue;
            }
            if let Some(tail) = rest.first_chunk::<4>() {
                let mut v = u64::from(b0 & 0x7f);
                let b1 = tail[0];
                v |= u64::from(b1 & 0x7f) << 7;
                if b1 < 0x80 {
                    buf = &rest[1..];
                    out.push(Self::zigzag(v));
                    i += 1;
                    continue;
                }
                let b2 = tail[1];
                v |= u64::from(b2 & 0x7f) << 14;
                if b2 < 0x80 {
                    buf = &rest[2..];
                    out.push(Self::zigzag(v));
                    i += 1;
                    continue;
                }
                let b3 = tail[2];
                v |= u64::from(b3 & 0x7f) << 21;
                if b3 < 0x80 {
                    buf = &rest[3..];
                    out.push(Self::zigzag(v));
                    i += 1;
                    continue;
                }
                let b4 = tail[3];
                v |= u64::from(b4 & 0x7f) << 28;
                if b4 < 0x80 {
                    buf = &rest[4..];
                    out.push(Self::zigzag(v));
                    i += 1;
                    continue;
                }
                self.buf = &rest[4..];
                let v = self.finish_varint_from(v, 35)?;
                buf = self.buf;
                out.push(Self::zigzag(v));
                i += 1;
                continue;
            }
            self.buf = rest;
            let v = self.finish_varint_from(u64::from(b0 & 0x7f), 7)?;
            buf = self.buf;
            out.push(Self::zigzag(v));
            i += 1;
        }
        self.buf = buf;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn i64_inline(&mut self) -> ThriftResult<i64> {
        Ok(Self::zigzag(self.varint_inline()?))
    }

    /// Skips a `list<binary>` (such as `path_in_schema`) without entering the
    /// generic recursive skipper.
    #[inline(always)]
    pub(crate) fn skip_binary_list(&mut self) -> ThriftResult<()> {
        let b = self.byte()?;
        if b == 0x00 || b == 0x08 {
            return Ok(());
        }
        if b & 0x0f == 8 {
            let short = b >> 4;
            let len = if short != 15 {
                usize::from(short)
            } else {
                let len = self.varint()?;
                if len > self.buf.len() as u64 {
                    return Err(ThriftError::TooManyElements);
                }
                len as usize
            };
            for _ in 0..len {
                self.binary()?;
            }
            return Ok(());
        }
        // Unexpected element type: pass the consumed header byte to the general
        // skipper to validate and skip it.
        self.skip_list_after_header(b)
    }

    /// Skips a `list<binary>` when its element nibble is `8` (or empty `0x00`),
    /// returning `None` on any non-canonical header, EOF, or overflow.
    #[inline(always)]
    pub(crate) fn skip_binary_list_canonical(&mut self) -> Option<()> {
        let b = self.byte_opt()?;
        // Common case: single-segment flat column path (`len = 1, elem = 8`).
        if b == 0x18 {
            self.binary_opt()?;
            return Some(());
        }
        if b == 0x00 || b == 0x08 {
            return Some(());
        }
        if b & 0x0f != 8 {
            return None;
        }
        let short = b >> 4;
        let len = if short != 15 {
            usize::from(short)
        } else {
            let (&b0, rest) = self.buf.split_first()?;
            let (v, tail) = if b0 < 0x80 {
                (u64::from(b0), rest)
            } else {
                long_varint_slice(rest, b0)?
            };
            if v > tail.len() as u64 {
                return None;
            }
            self.buf = tail;
            v as usize
        };
        for _ in 0..len {
            self.binary_opt()?;
        }
        Some(())
    }

    /// Skips a `list<i32>` or `list<i64>` whose element nibble matches
    /// `elem_nibble` (or empty `0x00`), returning `None` on any non-canonical
    /// header, EOF, or overflow.
    #[inline(always)]
    pub(crate) fn skip_varint_list_canonical(&mut self, elem_nibble: u8) -> Option<()> {
        let b = self.byte_opt()?;
        if b == 0x00 || b == elem_nibble {
            return Some(());
        }
        if b & 0x0f != elem_nibble {
            return None;
        }
        let short = b >> 4;
        let mut len = if short != 15 {
            usize::from(short)
        } else {
            let (&b0, rest) = self.buf.split_first()?;
            let (v, tail) = if b0 < 0x80 {
                (u64::from(b0), rest)
            } else {
                long_varint_slice(rest, b0)?
            };
            if v > tail.len() as u64 {
                return None;
            }
            self.buf = tail;
            v as usize
        };
        while len >= 8
            && let Some(chunk) = self.buf.first_chunk::<8>()
            && u64::from_ne_bytes(*chunk) & 0x8080_8080_8080_8080 == 0
        {
            self.buf = &self.buf[8..];
            len -= 8;
        }
        for _ in 0..len {
            self.skip_varint_opt()?;
        }
        Some(())
    }

    /// Skips a top-level struct (with [`MAX_SKIP_DEPTH`]).
    #[inline]
    pub(crate) fn skip_struct_top(&mut self) -> ThriftResult<()> {
        self.skip_struct(MAX_SKIP_DEPTH)
    }

    /// Skips a struct using an explicit remaining container-depth budget.
    #[inline]
    pub(crate) fn skip_struct_depth(&mut self, depth: u8) -> ThriftResult<()> {
        self.skip_struct(depth)
    }

    /// Skips `len` list or set elements using an explicit remaining depth budget.
    #[inline]
    pub(crate) fn skip_elements_depth(
        &mut self,
        elem: ElementType,
        len: usize,
        depth: u8,
    ) -> ThriftResult<()> {
        self.skip_elements(elem, len, depth)
    }

    /// Skips a single field value using an explicit remaining depth budget.
    #[inline]
    pub(crate) fn skip_value_depth(&mut self, ty: FieldType, depth: u8) -> ThriftResult<()> {
        self.skip_value(ty, depth)
    }

    /// Skips a list whose header byte `header` has already been consumed.
    #[cold]
    #[inline(never)]
    pub(crate) fn skip_list_after_header(&mut self, header: u8) -> ThriftResult<()> {
        let elem = header & 0x0f;
        let elem = ElementType::from_nibble(elem).ok_or(ThriftError::InvalidElementType(elem))?;
        let short = header >> 4;
        let len = if short != 15 {
            u64::from(short)
        } else {
            self.varint()?
        };
        if len > (self.buf.len() / elem.min_len()) as u64 {
            return Err(ThriftError::TooManyElements);
        }
        self.skip_elements(elem, len as usize, MAX_SKIP_DEPTH - 1)
    }

    #[inline(always)]
    pub(crate) fn zigzag(v: u64) -> i64 {
        (v >> 1) as i64 ^ -((v & 1) as i64)
    }

    /// Reads a `byte`.
    #[inline]
    pub fn i8(&mut self) -> ThriftResult<i8> {
        Ok(self.byte()? as i8)
    }

    /// Reads an `i16`; fails if the value is out of range.
    #[inline]
    pub fn i16(&mut self) -> ThriftResult<i16> {
        let v = self.varint()?;
        if v > u64::from(u16::MAX) {
            return Err(ThriftError::IntOverflow);
        }
        Ok(Self::zigzag(v) as i16)
    }

    /// Reads an `i32`; fails if the value is out of range.
    #[inline]
    pub fn i32(&mut self) -> ThriftResult<i32> {
        let v = self.varint()?;
        if v > u64::from(u32::MAX) {
            return Err(ThriftError::IntOverflow);
        }
        Ok(Self::zigzag(v) as i32)
    }

    /// Reads an `i64`.
    #[inline]
    pub fn i64(&mut self) -> ThriftResult<i64> {
        Ok(Self::zigzag(self.varint()?))
    }

    /// Reads a `double`.
    #[inline]
    pub fn double(&mut self) -> ThriftResult<f64> {
        let (bytes, rest) = self.buf.split_first_chunk::<8>().ok_or(ThriftError::Eof)?;
        self.buf = rest;
        Ok(f64::from_le_bytes(*bytes))
    }

    /// Reads a `binary`.
    #[inline]
    pub fn binary(&mut self) -> ThriftResult<&'a [u8]> {
        let len = self.varint()?;
        if len > self.buf.len() as u64 {
            return Err(ThriftError::Eof);
        }
        self.take(len as usize)
    }

    /// Reads a `string`.
    #[inline(never)]
    pub fn string(&mut self) -> ThriftResult<&'a str> {
        std::str::from_utf8(self.binary()?).map_err(|_| ThriftError::InvalidUtf8)
    }

    /// Reads a `bool` list element. Struct fields carry their value in the
    /// header instead: see [`FieldHeader::bool`].
    #[inline]
    pub fn bool(&mut self) -> ThriftResult<bool> {
        match self.byte()? {
            1 => Ok(true),
            // 0 is what the specification once said, and some writers follow.
            0 | 2 => Ok(false),
            b => Err(ThriftError::InvalidBool(b)),
        }
    }

    /// Reads the header of a list or set.
    #[inline(never)]
    pub fn list_header(&mut self) -> ThriftResult<ListHeader> {
        let b = self.byte()?;
        if b == 0 {
            return Ok(ListHeader {
                elem: ElementType::Byte,
                len: 0,
            });
        }
        let elem = b & 0x0f;
        let elem = ElementType::from_nibble(elem).ok_or(ThriftError::InvalidElementType(elem))?;
        let short = b >> 4;
        let len = if short != 15 {
            u64::from(short)
        } else {
            self.varint()?
        };
        if len > (self.buf.len() / elem.min_len()) as u64 {
            return Err(ThriftError::TooManyElements);
        }

        Ok(ListHeader {
            elem,
            len: len as usize,
        })
    }

    /// Reads the header of a map: key type, value type and length.
    fn map_header(&mut self) -> ThriftResult<(ElementType, ElementType, usize)> {
        let len = self.varint()?;
        if len == 0 {
            return Ok((ElementType::Byte, ElementType::Byte, 0));
        }
        let types = self.byte()?;
        let key = ElementType::from_nibble(types >> 4)
            .ok_or(ThriftError::InvalidElementType(types >> 4))?;
        let value = ElementType::from_nibble(types & 0x0f)
            .ok_or(ThriftError::InvalidElementType(types & 0x0f))?;
        if len > (self.buf.len() / (key.min_len() + value.min_len())) as u64 {
            return Err(ThriftError::TooManyElements);
        }

        Ok((key, value, len as usize))
    }

    /// Skips a value of type `ty`, such as an unknown field, following at
    /// most [`MAX_SKIP_DEPTH`] nested containers.
    #[inline]
    pub fn skip(&mut self, ty: FieldType) -> ThriftResult<()> {
        self.skip_value(ty, MAX_SKIP_DEPTH)
    }

    #[inline(never)]
    fn skip_struct(&mut self, depth: u8) -> ThriftResult<()> {
        let depth = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
        loop {
            let b = self.byte()?;
            let ty = b & 0x0f;
            if ty == 0 {
                return Ok(());
            }
            if ty > 13 {
                return Err(ThriftError::InvalidFieldType(ty));
            }
            // Ids do not matter here, but the long form must be read and validated.
            if b >> 4 == 0 {
                self.long_field_id()?;
            }
            match ty {
                1 | 2 => {}
                3 => {
                    self.take(1)?;
                }
                4..=6 => self.skip_varint()?,
                7 => {
                    self.take(8)?;
                }
                8 => {
                    self.binary()?;
                }
                9 | 10 => {
                    let inner = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
                    let list = self.list_header()?;
                    if matches!(
                        list.elem,
                        ElementType::I16 | ElementType::I32 | ElementType::I64
                    ) {
                        self.skip_varints(list.len)?;
                    } else {
                        self.skip_elements(list.elem, list.len, inner)?;
                    }
                }
                11 => self.skip_map(depth)?,
                12 => self.skip_struct(depth)?,
                13 => {
                    self.take(16)?;
                }
                _ => return Err(ThriftError::InvalidFieldType(ty)),
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn skip_map(&mut self, depth: u8) -> ThriftResult<()> {
        let depth = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
        let (key, value, len) = self.map_header()?;
        for _ in 0..len {
            self.skip_elements(key, 1, depth)?;
            self.skip_elements(value, 1, depth)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn skip_value(&mut self, ty: FieldType, depth: u8) -> ThriftResult<()> {
        match ty {
            FieldType::BooleanTrue | FieldType::BooleanFalse => Ok(()),
            FieldType::Byte => self.take(1).map(drop),
            FieldType::I16 | FieldType::I32 | FieldType::I64 => self.skip_varint(),
            FieldType::Double => self.take(8).map(drop),
            FieldType::Uuid => self.take(16).map(drop),
            FieldType::Binary => self.binary().map(drop),
            FieldType::Struct => self.skip_struct(depth),
            FieldType::List | FieldType::Set => {
                let depth = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
                let list = self.list_header()?;
                self.skip_elements(list.elem, list.len, depth)
            }
            FieldType::Map => self.skip_map(depth),
            FieldType::Stop => Err(ThriftError::InvalidFieldType(0)),
        }
    }

    #[inline(never)]
    fn skip_elements(&mut self, elem: ElementType, len: usize, depth: u8) -> ThriftResult<()> {
        let fixed = match elem {
            ElementType::Bool | ElementType::Byte => 1,
            ElementType::Double => 8,
            ElementType::Uuid => 16,
            ElementType::I16 | ElementType::I32 | ElementType::I64 => {
                for _ in 0..len {
                    self.skip_varint()?;
                }
                return Ok(());
            }
            ElementType::Binary => {
                for _ in 0..len {
                    self.binary()?;
                }
                return Ok(());
            }
            ElementType::Struct => {
                for _ in 0..len {
                    self.skip_struct(depth)?;
                }
                return Ok(());
            }
            ElementType::List | ElementType::Set | ElementType::Map => {
                let ty = match elem {
                    ElementType::List => FieldType::List,
                    ElementType::Set => FieldType::Set,
                    _ => FieldType::Map,
                };
                for _ in 0..len {
                    self.skip_value(ty, depth)?;
                }
                return Ok(());
            }
        };
        let n = len.checked_mul(fixed).ok_or(ThriftError::Eof)?;
        self.take(n).map(drop)
    }
}

/// Finishes skipping an unsigned varint starting at byte index `i` (`1..=9`),
/// taking and returning the slice by value so caller cursors stay in registers.
#[cold]
#[inline(never)]
fn finish_skip_varint(mut buf: &[u8], mut i: usize) -> Option<&[u8]> {
    while i < 10 {
        let (&b, rest) = buf.split_first()?;
        buf = rest;
        if b < 0x80 {
            return (i < 9 || b <= 1).then_some(buf);
        }
        i += 1;
    }
    None
}

/// Decodes a multi-byte unsigned varint whose first byte (`>= 0x80`) has been
/// consumed, taking and returning the slice by value so caller cursors stay in
/// registers.
#[cold]
#[inline(never)]
fn long_varint_slice(buf: &[u8], first: u8) -> Option<(u64, &[u8])> {
    let mut dec = Decoder::new(buf);
    let v = dec.long_varint(first).ok()?;
    Some((v, dec.buf))
}

/// Packs the 1..=8 LEB128 data bytes up through the first terminating byte
/// marked in `term = (!word) & 0x8080_8080_8080_8080` (`term != 0`) into the
/// low 56 bits without branches.
#[inline(always)]
fn decode_varint_le8(word: u64, term: u64) -> u64 {
    let kept = word & (term ^ term.wrapping_sub(1));
    let a = (kept & 0x007f_007f_007f_007f) | ((kept & 0x7f00_7f00_7f00_7f00) >> 1);
    let b = (a & 0x0000_3fff_0000_3fff) | ((a & 0x3fff_0000_3fff_0000) >> 2);
    (b & 0x0000_0000_0fff_ffff) | ((b & 0x0fff_ffff_0000_0000) >> 4)
}
