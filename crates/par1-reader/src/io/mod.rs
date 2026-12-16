//! Storage I/O abstractions, the logical request protocol, and read scheduling.
//!
//! This module separates storage access from request optimization:
//!
//! - **Sources** ([`ReadAt`] for sync, [`AsyncReadAt`] for async) provide
//!   positioned range reads over `&self` and describe their performance
//!   characteristics through [`IoHints`]. They are defined in `par1-io` and
//!   re-exported here.
//! - **Requests** ([`IoRequest`], [`RequestId`], [`IoIntent`], [`RangeKind`])
//!   represent logical Parquet byte ranges emitted by decoders and metadata
//!   loaders.
//! - **Scheduling** ([`IoScheduler`], [`IoBudget`]) turns logical requests into
//!   coalesced, split, and memory-budgeted [`IoFetch`]es and delivers the
//!   resulting bytes back to each [`RequestId`].

mod dispatch;
mod request;
mod scheduler;

pub(crate) use dispatch::{AsyncDispatcher, Requester, SyncDispatcher};
pub use par1_io::{AsyncReadAt, IoFuture, IoHints, ReadAt};
pub use request::{IoIntent, IoRequest, RangeKind, RequestId};
pub use scheduler::{FetchId, IoBudget, IoFetch, IoScheduler};
