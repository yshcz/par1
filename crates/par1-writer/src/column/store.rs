//! Storage of the data pages of a column chunk.
//!
//! Pages are encoded straight into segments: buffers that are never
//! reallocated while in use, so that every page byte is written once into
//! storage and once to the file. A page lies within one segment, except
//! that its values can be a buffer of the input array instead.

use par1_ir::buffer::IrBuf;

use par1_compress::SegmentBuf;

/// Largest capacity a segment grows to. A page whose upper bound is larger
/// gets a segment of its own size.
pub(crate) const SEGMENT_SIZE: usize = 4 << 20;

/// Smallest capacity of a new segment.
const MIN_SEGMENT_SIZE: usize = 64 << 10;

/// A run of chunk bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Span {
    /// Bytes `start..end` of segment `segment`: one or more whole pages, or
    /// the header and levels of a page whose values are referred to.
    Stored {
        segment: usize,
        start: usize,
        end: usize,
    },
    /// The values of a page, as the referred buffer of this index.
    Referred(usize),
}

/// The segments and pages of a chunk, with spare segments for the next.
#[derive(Debug, Default)]
pub(crate) struct ChunkStore {
    segments: Vec<SegmentBuf>,
    /// The pages in file order, merged where contiguous.
    spans: Vec<Span>,
    /// Bytes currently held in `spans` (not yet streamed out).
    len: usize,
    /// Bytes already drained directly to a streaming sink for the active chunk.
    streamed: usize,
    /// Page values that are slices of input arrays, kept alive here.
    referred: Vec<IrBuf<u8>>,
    /// Recycled segments, keeping their high-water mark of initialized bytes.
    pool: Vec<SegmentBuf>,
    spare_spans: Vec<Span>,
    spare_referred: Vec<IrBuf<u8>>,
    /// Bytes of the previous chunk, to size the first segment.
    hint: usize,
}

impl ChunkStore {
    /// Bytes of the pages pushed so far (including streamed pages).
    pub(crate) fn len(&self) -> usize {
        self.streamed + self.len
    }

    /// Bytes currently buffered in segments and referred slices (not yet drained).
    pub(crate) fn buffered_len(&self) -> usize {
        self.len
    }

    /// Writes all currently buffered spans in file order to `write`, resets the
    /// buffered length while keeping the chunk-relative offset intact, and retains
    /// only the largest segment buffer (cleared) for reuse on subsequent pages.
    pub(crate) fn drain_into(
        &mut self,
        mut write: impl FnMut(&[u8]) -> par1_format::errors::Result<()>,
    ) -> par1_format::errors::Result<u64> {
        let mut written = 0u64;
        for span in &self.spans {
            let bytes = match *span {
                Span::Stored {
                    segment,
                    start,
                    end,
                } => &self.segments[segment].as_slice()[start..end],
                Span::Referred(i) => self.referred[i].bytes(),
            };
            if !bytes.is_empty() {
                write(bytes)?;
                written += bytes.len() as u64;
            }
        }
        self.spans.clear();
        self.referred.clear();
        if self.segments.len() > 1 {
            if let Some(best) =
                (0..self.segments.len()).max_by_key(|&i| self.segments[i].capacity())
            {
                self.segments.swap(0, best);
            }
            self.segments.truncate(1);
        }
        if let Some(first) = self.segments.first_mut() {
            first.clear();
        }
        self.streamed += self.len;
        self.len = 0;
        Ok(written)
    }

    /// Returns the segment to write the next page to, with room for `need`
    /// more bytes.
    pub(crate) fn reserve(&mut self, need: usize) -> &mut SegmentBuf {
        let fits = self
            .segments
            .last()
            .is_some_and(|s| s.spare_capacity() >= need);

        if !fits {
            let want = match (self.segments.is_empty(), self.streamed > 0) {
                (true, _) => self.hint,
                (false, true) => need.saturating_add(need >> 3),
                (false, false) => self.len,
            };

            let segment = self.take_segment(need, want.clamp(MIN_SEGMENT_SIZE, SEGMENT_SIZE));
            self.segments.push(segment);
        }

        self.segments.last_mut().expect("pushed above")
    }

    /// The segment [`Self::reserve`] returned last.
    pub(crate) fn current(&mut self) -> &mut SegmentBuf {
        self.segments
            .last_mut()
            .expect("`reserve` was called before")
    }

    /// An empty segment with capacity for at least `need` bytes, from the
    /// pool if it has one, else of capacity `want.max(need)`.
    fn take_segment(&mut self, need: usize, want: usize) -> SegmentBuf {
        let largest = (0..self.pool.len()).max_by_key(|&i| self.pool[i].capacity());

        match largest {
            Some(i) if self.pool[i].capacity() >= need => self.pool.swap_remove(i),
            _ => {
                // Pages of a column have similar bounds, so a pool too
                // small for this one is likely too small for the next.
                self.pool.clear();
                SegmentBuf::with_capacity(want.max(need))
            }
        }
    }

    /// Records bytes `start..end` of the segment [`Self::reserve`] returned
    /// last as the next page.
    pub(crate) fn push_page(&mut self, start: usize, end: usize) {
        debug_assert!(start <= end);
        let segment = self.segments.len() - 1;
        debug_assert!(end <= self.segments[segment].len());
        self.len += end - start;

        match self.spans.last_mut() {
            Some(Span::Stored {
                segment: s, end: e, ..
            }) if *s == segment && *e == start => *e = end,
            _ => self.spans.push(Span::Stored {
                segment,
                start,
                end,
            }),
        }
    }

    /// Records `values` as the values of the page pushed last, which holds
    /// its header and levels.
    pub(crate) fn push_referred(&mut self, values: IrBuf<u8>) {
        self.len += values.len();
        self.spans.push(Span::Referred(self.referred.len()));
        self.referred.push(values);
    }

    /// Takes the chunk's segments, spans and referred buffers, leaving the
    /// store empty.
    pub(crate) fn take(&mut self) -> ChunkParts {
        self.hint = if self.streamed == 0 { self.len } else { 0 };
        self.streamed = 0;
        self.len = 0;
        let spans = std::mem::replace(&mut self.spans, std::mem::take(&mut self.spare_spans));
        let referred =
            std::mem::replace(&mut self.referred, std::mem::take(&mut self.spare_referred));
        let segments = self.segments.drain(..).map(SegmentBuf::into_vec).collect();
        ChunkParts {
            segments,
            spans,
            referred,
        }
    }

    /// Hands back the buffers of a chunk from [`Self::take`], releasing the
    /// input arrays it referred to.
    pub(crate) fn recycle(&mut self, parts: ChunkParts) {
        let ChunkParts {
            segments,
            mut spans,
            mut referred,
        } = parts;

        for segment in segments {
            self.pool.push(SegmentBuf::from_vec(segment));
        }

        spans.clear();
        referred.clear();

        if spans.capacity() > self.spare_spans.capacity() {
            self.spare_spans = spans;
        }

        if referred.capacity() > self.spare_referred.capacity() {
            self.spare_referred = referred;
        }
    }
}

/// The data pages of a chunk, taken from a [`ChunkStore`].
#[derive(Debug, Default)]
pub(crate) struct ChunkParts {
    pub(crate) segments: Vec<Vec<u8>>,
    /// The pages in file order.
    pub(crate) spans: Vec<Span>,
    pub(crate) referred: Vec<IrBuf<u8>>,
}

impl ChunkParts {
    /// The bytes of `span`.
    pub(crate) fn span(&self, span: &Span) -> &[u8] {
        match *span {
            Span::Stored {
                segment,
                start,
                end,
            } => &self.segments[segment][start..end],
            Span::Referred(i) => self.referred[i].bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_pages_merge() {
        let mut store = ChunkStore::default();
        let s = store.reserve(100);
        s.extend_from_slice(&[1; 30]);
        store.push_page(5, 10);
        store.push_page(10, 30);
        let s = store.reserve(10);
        s.extend_from_slice(&[2; 10]);
        store.push_page(32, 40);
        store.push_referred(IrBuf::from(vec![3u8; 7]));
        store.push_page(40, 40);
        assert_eq!(store.len(), 40);
        let parts = store.take();
        assert_eq!(parts.segments.len(), 1);
        assert_eq!(
            parts.spans,
            [
                Span::Stored {
                    segment: 0,
                    start: 5,
                    end: 30
                },
                Span::Stored {
                    segment: 0,
                    start: 32,
                    end: 40
                },
                Span::Referred(0),
                Span::Stored {
                    segment: 0,
                    start: 40,
                    end: 40
                },
            ]
        );
        assert_eq!(parts.span(&parts.spans[2]), [3; 7]);
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn segments_are_not_reallocated_and_are_reused() {
        let mut store = ChunkStore::default();
        let mut pointers = vec![];
        for page in [1000, 50_000, 60_000, SEGMENT_SIZE + 1, 10] {
            let s = store.reserve(page);
            let p = s.as_ptr();
            let start = s.len();
            s.tail_mut(page).fill(7);
            s.advance(page);
            assert_eq!(s.as_ptr(), p);
            pointers.push(p);
            store.push_page(start, start + page);
        }

        let parts = store.take();
        assert!(parts.segments.iter().any(|s| s.len() == SEGMENT_SIZE + 1));
        let total: usize = parts.spans.iter().map(|s| parts.span(s).len()).sum();
        assert_eq!(total, 1000 + 50_000 + 60_000 + SEGMENT_SIZE + 1 + 10);
        let capacities: usize = parts.segments.iter().map(Vec::capacity).sum();
        store.recycle(parts);
        assert!(store.reserve(1).capacity() > SEGMENT_SIZE);
        let parts = store.take();
        store.recycle(parts);
        let pooled: usize = store.pool.iter().map(SegmentBuf::capacity).sum();
        assert_eq!(pooled, capacities);
    }

    #[test]
    fn drain_into_preserves_offset_and_reuses_largest_segment() {
        let mut store = ChunkStore::default();
        let s0 = store.reserve(100);
        s0.extend_from_slice(b"hello");
        store.push_page(0, 5);
        store.push_referred(IrBuf::from(b"world!".to_vec()));
        let s1 = store.reserve(128 << 10);
        let big_ptr = s1.as_ptr();
        let big_cap = s1.capacity();
        let start = s1.len();
        s1.extend_from_slice(b"tail");
        store.push_page(start, start + 4);
        assert_eq!(store.len(), 15);
        assert_eq!(store.buffered_len(), 15);

        let mut out = Vec::new();
        let drained = store
            .drain_into(|bytes| {
                out.extend_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(drained, 15);
        assert_eq!(out, b"helloworld!tail");
        assert_eq!(store.len(), 15);
        assert_eq!(store.buffered_len(), 0);
        assert_eq!(store.segments.len(), 1);
        assert_eq!(store.segments[0].as_ptr(), big_ptr);
        assert_eq!(store.segments[0].capacity(), big_cap);

        let s_next = store.reserve(100 << 10);
        assert_eq!(s_next.as_ptr(), big_ptr);
        s_next.extend_from_slice(b"more");
        store.push_page(0, 4);
        assert_eq!(store.len(), 19);
        assert_eq!(store.buffered_len(), 4);
        let parts = store.take();
        assert_eq!(store.len(), 0);
        assert_eq!(store.buffered_len(), 0);
        assert_eq!(parts.spans.len(), 1);
        assert_eq!(parts.span(&parts.spans[0]), b"more");
    }
}
