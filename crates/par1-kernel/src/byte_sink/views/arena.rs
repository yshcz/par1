//! Arena slab pooling, sealing, and compaction slot helpers for
//! [`ViewSink`](super::ViewSink).

use par1_format::errors::Result;
use par1_ir::buffer::IrBuf;
use par1_ir::values::{MAX_VIEW_OFFSET, checked_view_buf_index};

use super::super::errors::{CompactAction, reserve_err, reserve_vec, too_many_view_buffers};

/// Deferred drop hook receiving a sealed arena's `Vec<u8>` after the last
/// [`IrBuf<u8>`] clone drops.
pub trait ArenaRelease: Send + 'static {
    /// Returns the released buffer to the caller's pool.
    fn release(self, vec: Vec<u8>);
}

impl ArenaRelease for () {
    #[inline]
    fn release(self, _vec: Vec<u8>) {}
}

/// Buffer-pool hooks for allocating, trimming, and recycling arena `Vec<u8>`
/// slabs without exposing mutable bytes while an [`IrBuf<u8>`] is live.
pub trait ArenaPool {
    /// Drop hook attached to sealed [`IrBuf<u8>`] buffers.
    type Releaser: ArenaRelease;

    /// Acquires a buffer with capacity for at least `need` bytes (hinted by `est`).
    fn acquire(&self, need: usize, est: usize) -> Result<Vec<u8>>;

    /// Optionally acquires a tighter replacement buffer before sealing.
    #[inline]
    fn acquire_trimmed(&self, _len: usize, _cap: usize) -> Option<Vec<u8>> {
        None
    }

    /// Returns an unused buffer that was replaced before sealing.
    #[inline]
    fn release_unused(&self, _vec: Vec<u8>) {}

    /// Optionally creates a deferred drop hook for a sealed buffer.
    #[inline]
    fn release_hook(&self, _len: usize, _cap: usize) -> Option<Self::Releaser> {
        None
    }
}

impl ArenaPool for () {
    type Releaser = ();

    #[inline]
    fn acquire(&self, need: usize, est: usize) -> Result<Vec<u8>> {
        let cap = need.max(est).min(MAX_VIEW_OFFSET);
        let mut vec = Vec::new();
        vec.try_reserve(cap)
            .map_err(|e| reserve_err::<u8>(cap, e))?;
        Ok(vec)
    }
}

/// Deferred drop hook receiving a sealed arena `Vec<u8>` once the last
/// [`IrBuf<u8>`] clone drops.
pub type SlabDrop = Box<dyn FnOnce(Vec<u8>) + Send + 'static>;

/// Plain-`Vec` slab lifecycle callbacks decoupling [`ViewSink`](super::ViewSink) from
/// caller-specific pool types.
pub struct SlabOps<'a> {
    pub(crate) alloc: &'a mut dyn FnMut(usize) -> Result<Vec<u8>>,
    pub(crate) seal: &'a mut dyn FnMut(usize, usize) -> (Option<Vec<u8>>, Option<SlabDrop>),
    pub(crate) release: &'a mut dyn FnMut(Vec<u8>),
}

impl<'a> SlabOps<'a> {
    /// Builds plain-`Vec` slab callbacks from caller closures.
    #[inline(always)]
    pub fn new(
        alloc: &'a mut dyn FnMut(usize) -> Result<Vec<u8>>,
        seal: &'a mut dyn FnMut(usize, usize) -> (Option<Vec<u8>>, Option<SlabDrop>),
        release: &'a mut dyn FnMut(Vec<u8>),
    ) -> Self {
        Self {
            alloc,
            seal,
            release,
        }
    }
}

/// Seals `vec` into an immutable [`IrBuf<u8>`], attaching `on_drop` if present.
#[inline]
pub(super) fn seal_vec_hook(vec: Vec<u8>, on_drop: Option<SlabDrop>) -> IrBuf<u8> {
    match on_drop {
        Some(hook) => IrBuf::from_vec_with_drop(vec, hook),
        None => IrBuf::from_vec(vec),
    }
}

#[inline]
pub(super) fn finish_sealed_arena(
    arena: &mut Vec<u8>,
    trim: Option<Vec<u8>>,
    hook: Option<SlabDrop>,
) -> (IrBuf<u8>, Option<Vec<u8>>) {
    if let Some(mut dst) = trim {
        dst.clear();
        dst.extend_from_slice(arena);
        let mut old = std::mem::take(arena);
        old.clear();
        (seal_vec_hook(dst, hook), Some(old))
    } else {
        (seal_vec_hook(std::mem::take(arena), hook), None)
    }
}

#[inline]
pub(super) fn seal_arena_with(
    slabs: Option<&mut SlabOps<'_>>,
    len: usize,
    cap: usize,
    seal: impl FnOnce(Option<Vec<u8>>, Option<SlabDrop>) -> Option<(u32, Option<Vec<u8>>)>,
) {
    if let Some(s) = slabs {
        let (trim, hook) = (s.seal)(len, cap);
        if let Some((_, Some(old))) = seal(trim, hook) {
            (s.release)(old);
        }
    } else {
        seal(None, None);
    }
}

#[inline]
pub(super) fn alloc_slab(s: &mut SlabOps<'_>, need: usize) -> Result<Vec<u8>> {
    let mut slab = (s.alloc)(need)?;
    slab.clear();
    reserve_vec(&mut slab, need)?;
    Ok(slab)
}

#[inline]
fn copy_span_slot(
    src: &IrBuf<u8>,
    start: usize,
    end: usize,
    idx: usize,
    alloc_span: &mut dyn FnMut(usize, usize) -> Result<(Vec<u8>, Option<SlabDrop>)>,
) -> Result<IrBuf<u8>> {
    let len = end
        .checked_sub(start)
        .filter(|&n| n > 0 && end <= src.len() && n <= MAX_VIEW_OFFSET)
        .expect("invalid span");
    let (mut dst, hook) = alloc_span(len, idx)?;
    dst.clear();
    reserve_vec(&mut dst, len)?;
    dst.extend_from_slice(&src.bytes()[start..end]);
    Ok(seal_vec_hook(dst, hook))
}

pub(super) type SlotRemap = Option<(u32, usize, usize)>;

#[inline]
pub(super) fn prepare_compact_slots(
    old_bufs: &mut [Option<IrBuf<u8>>],
    actions: &[CompactAction],
    alloc_span: &mut dyn FnMut(usize, usize) -> Result<(Vec<u8>, Option<SlabDrop>)>,
) -> Result<(Vec<IrBuf<u8>>, Vec<SlotRemap>)> {
    let (mut kept, mut remaps) = (Vec::new(), vec![None; old_bufs.len()]);
    for (i, &act) in actions.iter().enumerate() {
        let (buf, start, end) = match act {
            CompactAction::Keep => {
                let b = old_bufs[i].take().unwrap();
                let end = b.len();
                (b, 0, end)
            }
            CompactAction::Span { start, end } => (
                copy_span_slot(old_bufs[i].as_ref().unwrap(), start, end, i, alloc_span)?,
                start,
                end,
            ),
            CompactAction::Pack | CompactAction::Drop => continue,
        };
        let ni = checked_view_buf_index(kept.len()).ok_or_else(too_many_view_buffers)?;
        reserve_vec(&mut kept, 1)?;
        kept.push(buf);
        remaps[i] = Some((ni, start, end));
    }
    Ok((kept, remaps))
}

#[inline(always)]
pub(super) fn remap_kept_view(
    oi: usize,
    oo: usize,
    len: usize,
    remaps: &[SlotRemap],
    actions: &[CompactAction],
) -> Option<(u32, u32)> {
    if let Some((ni, sub, max_end)) = remaps[oi] {
        assert!(
            oo >= sub && oo.checked_add(len).is_some_and(|e| e <= max_end),
            "view outside span"
        );
        return Some((
            ni,
            u32::try_from(oo - sub).expect("rebased offset exceeds u32"),
        ));
    }
    assert!(
        matches!(actions[oi], CompactAction::Pack),
        "compaction dropped a slot with live view references"
    );
    None
}
