//! The pages of a column chunk as stored: their thrift headers, read with a
//! minimal compact protocol decoder of its own, and their bodies before
//! decompression.

use bytes::Bytes;
use parquet::file::metadata::ColumnChunkMetaData;

pub const DATA_PAGE: i32 = 0;
pub const DICTIONARY_PAGE: i32 = 2;
pub const DATA_PAGE_V2: i32 = 3;

/// The fields of a `DataPageHeaderV2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V2 {
    pub num_values: i32,
    pub num_nulls: i32,
    pub num_rows: i32,
    pub encoding: i32,
    pub def_len: i32,
    pub rep_len: i32,
    pub is_compressed: bool,
}

#[derive(Debug, Clone)]
pub struct RawPage {
    /// File offset of the header.
    pub offset: u64,
    pub header_len: usize,
    pub page_type: i32,
    pub uncompressed: usize,
    pub compressed: usize,
    pub crc: Option<i32>,
    pub v2: Option<V2>,
    /// The body as stored.
    pub body: Bytes,
}

impl RawPage {
    pub fn len(&self) -> usize {
        self.header_len + self.compressed
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn byte(&mut self) -> Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or("header truncated")?;
        self.pos += 1;
        Ok(b)
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for shift in (0..70).step_by(7) {
            let b = self.byte()?;
            v |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }

        Err("varint too long".into())
    }

    fn zigzag(&mut self) -> Result<i64, String> {
        let v = self.varint()?;
        Ok((v >> 1) as i64 ^ -((v & 1) as i64))
    }

    fn i32(&mut self) -> Result<i32, String> {
        i32::try_from(self.zigzag()?).map_err(|e| e.to_string())
    }

    /// The next field's (type, id), or `None` at the stop byte.
    fn field(&mut self, last: &mut i16) -> Result<Option<(u8, i16)>, String> {
        let b = self.byte()?;

        if b == 0 {
            return Ok(None);
        }

        let delta = (b >> 4) as i16;
        let id = if delta == 0 {
            self.zigzag()? as i16
        } else {
            *last + delta
        };

        *last = id;

        Ok(Some((b & 0x0F, id)))
    }

    fn skip(&mut self, field_type: u8) -> Result<(), String> {
        match field_type {
            1 | 2 => {}
            3 => self.pos += 1,
            4..=6 => {
                self.varint()?;
            }
            7 => self.pos += 8,
            8 => {
                let len = self.varint()? as usize;
                self.pos += len;
            }
            9 | 10 => {
                let h = self.byte()?;
                let n = match h >> 4 {
                    15 => self.varint()? as usize,
                    n => n as usize,
                };

                for _ in 0..n {
                    match h & 0x0F {
                        // Booleans in lists are one byte each
                        1 | 2 => self.pos += 1,
                        t => self.skip(t)?,
                    }
                }
            }
            12 => {
                let mut last = 0;
                while let Some((t, _)) = self.field(&mut last)? {
                    self.skip(t)?;
                }
            }
            t => return Err(format!("unexpected thrift type {t}")),
        }

        if self.pos > self.buf.len() {
            return Err("header truncated".into());
        }

        Ok(())
    }

    fn v2(&mut self) -> Result<V2, String> {
        let mut v2 = V2 {
            is_compressed: true,
            ..V2::default()
        };

        let mut last = 0;
        while let Some((t, id)) = self.field(&mut last)? {
            match (id, t) {
                (1, 5) => v2.num_values = self.i32()?,
                (2, 5) => v2.num_nulls = self.i32()?,
                (3, 5) => v2.num_rows = self.i32()?,
                (4, 5) => v2.encoding = self.i32()?,
                (5, 5) => v2.def_len = self.i32()?,
                (6, 5) => v2.rep_len = self.i32()?,
                (7, 1) => v2.is_compressed = true,
                (7, 2) => v2.is_compressed = false,
                (_, t) => self.skip(t)?,
            }
        }

        Ok(v2)
    }
}

struct Header {
    len: usize,
    page_type: i32,
    uncompressed: usize,
    compressed: usize,
    crc: Option<i32>,
    v2: Option<V2>,
}

/// Reads the page header at the start of `buf`.
fn header(buf: &[u8]) -> Result<Header, String> {
    let mut r = Reader { buf, pos: 0 };
    let (mut page_type, mut uncompressed, mut compressed) = (None, None, None);
    let (mut crc, mut v2) = (None, None);
    let mut last = 0;
    while let Some((t, id)) = r.field(&mut last)? {
        match (id, t) {
            (1, 5) => page_type = Some(r.i32()?),
            (2, 5) => uncompressed = Some(r.i32()?),
            (3, 5) => compressed = Some(r.i32()?),
            (4, 5) => crc = Some(r.i32()?),
            (8, 12) => v2 = Some(r.v2()?),
            (_, t) => r.skip(t)?,
        }
    }

    let size = |v: Option<i32>, what: &str| -> Result<usize, String> {
        let v = v.ok_or_else(|| format!("no {what}"))?;
        usize::try_from(v).map_err(|_| format!("negative {what} {v}"))
    };

    Ok(Header {
        len: r.pos,
        page_type: page_type.ok_or("no page type")?,
        uncompressed: size(uncompressed, "uncompressed_page_size")?,
        compressed: size(compressed, "compressed_page_size")?,
        crc,
        v2,
    })
}

/// The pages of the column chunk `col` of `file`, in file order.
pub fn chunk_pages(file: &Bytes, col: &ColumnChunkMetaData) -> Result<Vec<RawPage>, String> {
    let (start, len) = col.byte_range();
    let end = start + len;

    if end > file.len() as u64 {
        return Err(format!("chunk {start}+{len} past the file end"));
    }

    let mut pages = vec![];
    let mut at = start;
    while at < end {
        let rest = &file[at as usize..end as usize];
        let h = header(rest).map_err(|e| format!("page at {at}: {e}"))?;
        let body_end = h.len + h.compressed;

        if body_end > rest.len() {
            return Err(format!("page at {at} ends past the chunk"));
        }

        pages.push(RawPage {
            offset: at,
            header_len: h.len,
            page_type: h.page_type,
            uncompressed: h.uncompressed,
            compressed: h.compressed,
            crc: h.crc,
            v2: h.v2,
            body: file.slice(at as usize + h.len..at as usize + body_end),
        });

        at += body_end as u64;
    }

    Ok(pages)
}
