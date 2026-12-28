//! Append-only binary WAL (`UFW1`) and OS-level exclusive directory locking
//! (`std::fs::File::try_lock`).

mod frame;
mod lock;
mod replay;
mod sync;
mod writer;

pub(crate) use frame::check_frame_lens;
pub use frame::{WAL_HEADER_LEN, WalOp, WalVector};
#[cfg(feature = "__internals")]
pub use frame::{WAL_MAGIC, WAL_VERSION};
pub use lock::DirLock;
#[cfg(feature = "__internals")]
pub use replay::{WalDamage, WalReplayResult, replay_wal, replay_wal_with};
pub use replay::{rewrite_wal, scan_wal};
pub(crate) use sync::WalSync;
pub use writer::WalWriter;
