//! Encoding into a `Vec<u8>`.

use super::{ElementType, FieldType, MAX_VARINT_LEN};

/// Encodes the fields of one struct (or union: a struct with one field) and
/// tracks the previous field id for the short field header form.
///
/// An encoder is a pointer and an id, so a nested struct or a struct per list
/// element costs nothing beyond its bytes. Each struct, nested ones too, is
/// finished by [`end`](Self::end), which writes the stop byte.
///
/// Fields should be written in increasing id order: any order decodes, but
/// only an increase of 1 to 15 takes the one-byte header.
#[derive(Debug)]
pub struct StructEncoder<'a> {
    out: &'a mut Vec<u8>,
    last_id: i16,
}

impl<'a> StructEncoder<'a> {
    /// Starts a struct at the end of `out`.
    #[inline]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out, last_id: 0 }
    }

    /// Writes the header of field `id` of type `ty`; the value follows.
    #[inline(never)]
    fn field_header(&mut self, ty: FieldType, id: i16) {
        let delta = i32::from(id) - i32::from(self.last_id);
        if (1..=15).contains(&delta) {
            self.out.push(((delta as u8) << 4) | ty as u8);
        } else {
            self.long_field_header(ty, id);
        }
        self.last_id = id;
    }

    #[cold]
    #[inline(never)]
    fn long_field_header(&mut self, ty: FieldType, id: i16) {
        self.out.push(ty as u8);
        encode_zigzag(self.out, i64::from(id));
    }

    /// Writes a `bool` field; the value is in the field header.
    #[inline(never)]
    pub fn bool(&mut self, id: i16, v: bool) {
        let ty = if v {
            FieldType::BooleanTrue
        } else {
            FieldType::BooleanFalse
        };
        self.field_header(ty, id);
    }

    /// Writes a `byte` field.
    #[inline(never)]
    pub fn i8(&mut self, id: i16, v: i8) {
        self.field_header(FieldType::Byte, id);
        self.out.push(v as u8);
    }

    /// Writes an `i16` field.
    #[inline(never)]
    pub fn i16(&mut self, id: i16, v: i16) {
        self.field_header(FieldType::I16, id);
        encode_zigzag(self.out, i64::from(v));
    }

    /// Writes an `i32` field.
    #[inline(never)]
    pub fn i32(&mut self, id: i16, v: i32) {
        self.field_header(FieldType::I32, id);
        encode_zigzag(self.out, i64::from(v));
    }

    /// Writes an `i64` field.
    #[inline(never)]
    pub fn i64(&mut self, id: i16, v: i64) {
        self.field_header(FieldType::I64, id);
        encode_zigzag(self.out, v);
    }

    /// Writes a `double` field.
    #[inline(never)]
    pub fn double(&mut self, id: i16, v: f64) {
        self.field_header(FieldType::Double, id);
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes a `binary` field.
    #[inline(never)]
    pub fn binary(&mut self, id: i16, v: &[u8]) {
        self.field_header(FieldType::Binary, id);
        write_binary(self.out, v);
    }

    /// Writes a `string` field.
    #[inline]
    pub fn string(&mut self, id: i16, v: &str) {
        self.binary(id, v.as_bytes());
    }

    /// Writes a `bool` field if `v` is `Some`.
    #[inline(never)]
    pub fn opt_bool(&mut self, id: i16, v: Option<bool>) {
        if let Some(v) = v {
            self.bool(id, v);
        }
    }

    /// Writes an `i16` field if `v` is `Some`.
    #[inline(never)]
    pub fn opt_i16(&mut self, id: i16, v: Option<i16>) {
        if let Some(v) = v {
            self.i16(id, v);
        }
    }

    /// Writes an `i32` field if `v` is `Some`.
    #[inline(never)]
    pub fn opt_i32(&mut self, id: i16, v: Option<i32>) {
        if let Some(v) = v {
            self.i32(id, v);
        }
    }

    /// Writes an `i64` field if `v` is `Some`.
    #[inline(never)]
    pub fn opt_i64(&mut self, id: i16, v: Option<i64>) {
        if let Some(v) = v {
            self.i64(id, v);
        }
    }

    /// Writes a `binary` field if `v` is `Some`.
    #[inline(never)]
    pub fn opt_binary(&mut self, id: i16, v: Option<&[u8]>) {
        if let Some(v) = v {
            self.binary(id, v);
        }
    }

    /// Writes a `string` field if `v` is `Some`.
    #[inline]
    pub fn opt_string(&mut self, id: i16, v: Option<&str>) {
        self.opt_binary(id, v.map(str::as_bytes));
    }

    /// Starts a struct or union field. Its fields have their own ids; finish
    /// it with [`end`](Self::end) before writing to `self` again.
    #[inline(never)]
    #[must_use = "the nested struct must be finished with `end`"]
    pub fn begin_struct(&mut self, id: i16) -> StructEncoder<'_> {
        self.field_header(FieldType::Struct, id);
        StructEncoder::new(self.out)
    }

    /// Writes a struct field without fields, such as a member of a union of
    /// empty structs (`TimeUnit::MILLIS`).
    #[inline(never)]
    pub fn empty_struct(&mut self, id: i16) {
        self.field_header(FieldType::Struct, id);
        self.out.push(0);
    }

    /// Starts a list field of `len` elements of type `elem`. Write exactly
    /// `len` elements of that type to the returned writer; `len` must be at
    /// most `i32::MAX`.
    #[inline(never)]
    pub fn begin_list(&mut self, id: i16, elem: ElementType, len: usize) -> ListEncoder<'_> {
        self.field_header(FieldType::List, id);
        write_list_header(self.out, elem, len);
        ListEncoder { out: self.out }
    }

    /// Writes the stop byte that ends the struct.
    #[inline(never)]
    pub fn end(&mut self) {
        self.out.push(0);
    }
}

/// Writes the elements of a list, after its header. Elements have no field
/// ids, so a struct element is a fresh [`StructEncoder`].
#[derive(Debug)]
pub struct ListEncoder<'a> {
    out: &'a mut Vec<u8>,
}

impl ListEncoder<'_> {
    /// Writes a `bool` element: one byte, 1 for true and 2 for false.
    #[inline]
    pub fn bool(&mut self, v: bool) {
        self.out.push(if v { 1 } else { 2 });
    }

    /// Writes a `byte` element.
    #[inline]
    pub fn i8(&mut self, v: i8) {
        self.out.push(v as u8);
    }

    /// Writes an `i16` element.
    #[inline]
    pub fn i16(&mut self, v: i16) {
        encode_zigzag(self.out, i64::from(v));
    }

    /// Writes an `i32` element.
    #[inline]
    pub fn i32(&mut self, v: i32) {
        encode_zigzag(self.out, i64::from(v));
    }

    /// Writes an `i64` element.
    #[inline]
    pub fn i64(&mut self, v: i64) {
        encode_zigzag(self.out, v);
    }

    /// Writes a `double` element.
    #[inline]
    pub fn double(&mut self, v: f64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes a `binary` element.
    #[inline]
    pub fn binary(&mut self, v: &[u8]) {
        write_binary(self.out, v);
    }

    /// Writes a `string` element.
    #[inline]
    pub fn string(&mut self, v: &str) {
        write_binary(self.out, v.as_bytes());
    }

    /// Starts a struct or union element; finish it with
    /// [`StructEncoder::end`].
    #[inline]
    #[must_use = "the struct must be finished with `end`"]
    pub fn begin_struct(&mut self) -> StructEncoder<'_> {
        StructEncoder::new(self.out)
    }

    /// Starts a list element of `len` elements of type `elem`.
    #[inline]
    pub fn begin_list(&mut self, elem: ElementType, len: usize) -> ListEncoder<'_> {
        write_list_header(self.out, elem, len);
        ListEncoder { out: self.out }
    }
}

/// Appends `v` as an unsigned LEB128 varint.
#[inline]
pub fn encode_varint(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
    } else {
        write_long_varint(out, v);
    }
}

#[inline(never)]
fn write_long_varint(out: &mut Vec<u8>, mut v: u64) {
    let mut buf = [0u8; MAX_VARINT_LEN];
    let mut n = 0;
    while v >= 0x80 {
        buf[n] = v as u8 | 0x80;
        v >>= 7;
        n += 1;
    }
    buf[n] = v as u8;
    out.extend_from_slice(&buf[..=n]);
}

/// Appends `v` as a zigzag varint, the encoding of `i16`, `i32` and `i64`.
#[inline(never)]
pub fn encode_zigzag(out: &mut Vec<u8>, v: i64) {
    encode_varint(out, ((v << 1) ^ (v >> 63)) as u64);
}

#[inline(never)]
fn write_binary(out: &mut Vec<u8>, v: &[u8]) {
    encode_varint(out, v.len() as u64);
    out.extend_from_slice(v);
}

#[inline(never)]
fn write_list_header(out: &mut Vec<u8>, elem: ElementType, len: usize) {
    debug_assert!(i32::try_from(len).is_ok(), "list of {len} elements");
    if len < 15 {
        out.push(((len as u8) << 4) | elem as u8);
    } else {
        out.push(0xf0 | elem as u8);
        encode_varint(out, len as u64);
    }
}

/// The length of `v` as a varint.
#[inline]
pub const fn varint_len(v: u64) -> usize {
    // One byte per started group of 7 bits, and one byte for zero.
    let bits = 64 - (v | 1).leading_zeros() as usize;
    bits.div_ceil(7)
}
