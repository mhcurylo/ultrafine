//! Append-only binary WAL (`UFW1`) and OS-level exclusive directory locking
//! (`std::fs::File::try_lock`).

mod frame;
mod lock;
mod replay;
mod sync;
mod writer;

pub use frame::{WAL_HEADER_LEN, WalOp, WalVector};
#[cfg(feature = "__internals")]
pub use frame::{WAL_MAGIC, WAL_VERSION};
pub use lock::DirLock;
#[cfg(feature = "__internals")]
pub use replay::WalReplayResult;
#[cfg(feature = "__internals")]
pub use replay::replay_wal;
pub use replay::replay_wal_with;
pub(crate) use sync::WalSync;
pub use writer::WalWriter;
