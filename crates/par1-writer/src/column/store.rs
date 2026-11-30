//! Storage of the data pages of a column chunk.
//!
//! Pages are encoded straight into segments: buffers that are never
//! reallocated while in use, so that every page byte is written once into
//! storage and once to the file. A page lies within one segment, except
//! that its values can be a buffer of the input array instead.

use par1_ir::buffer::SharedBuffer;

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
    /// Bytes in `spans`.
    len: usize,
    /// Page values that are slices of input arrays, kept alive here.
    referred: Vec<SharedBuffer>,
    /// Recycled segments, keeping their high-water mark of initialized bytes.
    pool: Vec<SegmentBuf>,
    spare_spans: Vec<Span>,
    spare_referred: Vec<SharedBuffer>,
    /// Bytes of the previous chunk, to size the first segment.
    hint: usize,
}

impl ChunkStore {
    /// Bytes of the pages pushed so far.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Returns the segment to write the next page to, with room for `need`
    /// more bytes.
    pub(crate) fn reserve(&mut self, need: usize) -> &mut SegmentBuf {
        let fits = self
            .segments
            .last()
            .is_some_and(|s| s.spare_capacity() >= need);

        if !fits {
            let want = match self.segments.is_empty() {
                true => self.hint,
                false => self.len,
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
    pub(crate) fn push_referred(&mut self, values: SharedBuffer) {
        self.len += values.len();
        self.spans.push(Span::Referred(self.referred.len()));
        self.referred.push(values);
    }

    /// Takes the chunk's segments, spans and referred buffers, leaving the
    /// store empty.
    pub(crate) fn take(&mut self) -> ChunkParts {
        self.hint = self.len;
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
    pub(crate) referred: Vec<SharedBuffer>,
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
        store.push_referred(SharedBuffer::from(vec![3u8; 7]));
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
}
