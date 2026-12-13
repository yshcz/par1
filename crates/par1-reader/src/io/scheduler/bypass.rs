//! Direct pass-through mode (`IoHints::in_memory`): skips coalescing,
//! splitting, and byte budgets while preserving ordering and input validation.

use std::collections::HashSet;

use bytes::Bytes;
use par1_format::errors::Result;

use super::{
    FetchId, InFlightFetches, IoClass, IoFetch, IoIntent, IoPrio, IoRequest, RequestId, SortKey,
    validate_and_register_live,
};

#[derive(Debug)]
pub(super) struct BypassRequest {
    class: IoClass,
    prio: IoPrio,
    sort: SortKey,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BypassFetch {
    id: RequestId,
    intent: IoIntent,
}

/// Pass-through scheduler state emitting one [`IoFetch`] per [`IoRequest`].
#[derive(Debug, Default)]
pub(super) struct BypassState {
    pub(super) pending: Vec<BypassRequest>,
    pub(super) live: HashSet<RequestId>,
    pub(super) in_flight: InFlightFetches<BypassFetch>,
}

impl BypassState {
    pub(super) fn enqueue(&mut self, requests: &[IoRequest]) -> Result<()> {
        validate_and_register_live(&mut self.live, requests)?;
        self.pending.reserve(requests.len());
        for r in requests {
            self.pending.push(BypassRequest {
                class: IoClass::from_intent(r.intent),
                prio: IoPrio(r.priority),
                sort: SortKey::from_request(r),
            });
        }
        Ok(())
    }

    pub(super) fn next_fetches(&mut self, out: &mut Vec<IoFetch>) {
        if self.pending.is_empty() {
            return;
        }
        par1_ir::sort::sort_by(&mut self.pending, |a, b| {
            (a.class, a.prio, a.sort) < (b.class, b.prio, b.sort)
        });
        out.reserve(self.pending.len());
        for req in self.pending.drain(..) {
            let id = self.in_flight.insert(
                req.sort.len(),
                BypassFetch {
                    id: req.sort.id,
                    intent: req.class.into_intent(),
                },
            );
            out.push(IoFetch {
                id,
                range: req.sort.range(),
                priority: req.prio.0,
            });
        }
    }

    pub(super) fn complete(
        &mut self,
        id: FetchId,
        data: Bytes,
        out: &mut Vec<(RequestId, Bytes)>,
    ) -> Result<()> {
        let fetch = self.in_flight.take_checked(id, data.len() as u64)?;
        self.live.remove(&fetch.id);
        out.push((fetch.id, data));
        Ok(())
    }

    pub(super) fn fail(&mut self, id: FetchId, out: &mut Vec<(RequestId, IoIntent)>) -> Result<()> {
        let fetch = self.in_flight.remove(id)?;
        self.live.remove(&fetch.id);
        out.push((fetch.id, fetch.intent));
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn assert_invariants(&self) {
        self.in_flight.assert_invariants();
        let mut expected_live = HashSet::new();
        for req in &self.pending {
            assert!(expected_live.insert(req.sort.id));
        }
        for entry in self.in_flight.entries.values() {
            assert!(expected_live.insert(entry.value.id));
        }
        assert_eq!(self.live, expected_live);
    }
}
