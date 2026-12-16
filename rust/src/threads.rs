//! Thread control: a store-level [`ThreadBudget`] and a per-query [`Threads`] cap.
//!
//! Threads are spawned in exactly one place: [`ThreadBudget::new`] with `n > 1` builds one rayon
//! pool, once, for the store (or for every collection of a `StoreManager`). Queries never spawn
//! or join threads; they only choose how many of the budget's threads their scan may occupy.

use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::error::{Result, UltrafineError};

/// Per-call thread cap for a scan: `None` uses every thread of the pool the call runs in,
/// `Some(k)` at most `k` of them (clamped to the pool size), and `Some(1)` runs inline on the
/// calling thread without touching rayon.
pub type Threads = Option<NonZeroUsize>;

/// `Some(1)`: run inline.
pub const INLINE: Threads = Some(NonZeroUsize::MIN);

/// Where a store's scans run. Cloning shares the same pool.
#[derive(Clone, Default)]
pub enum ThreadBudget {
    /// Rayon's global pool (`RAYON_NUM_THREADS`, else one thread per CPU), created lazily by
    /// rayon on the first parallel scan.
    #[default]
    Global,
    /// Every scan runs on the calling thread; no thread is ever spawned (fork-safe).
    Inline,
    /// A pool owned by this budget. Its threads live as long as the last clone; not fork-safe.
    Pool(Arc<rayon::ThreadPool>),
}

impl std::fmt::Debug for ThreadBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Global => f.write_str("Global"),
            Self::Inline => f.write_str("Inline"),
            Self::Pool(p) => write!(f, "Pool({})", p.current_num_threads()),
        }
    }
}

impl ThreadBudget {
    /// `None` → [`Self::Global`], `1` → [`Self::Inline`], `n > 1` → a new pool of `n` threads.
    ///
    /// # Errors
    /// `InvalidParameter` if the OS refuses to spawn the pool's threads.
    pub fn new(threads: Threads) -> Result<Self> {
        match threads {
            None => Ok(Self::Global),
            Some(n) if n.get() == 1 => Ok(Self::Inline),
            Some(n) => rayon::ThreadPoolBuilder::new()
                .num_threads(n.get())
                .thread_name(|i| format!("ultrafine-{i}"))
                .build()
                .map(|p| Self::Pool(Arc::new(p)))
                .map_err(|e| {
                    UltrafineError::InvalidParameter(format!("cannot build a {n}-thread pool: {e}"))
                }),
        }
    }

    /// The budget's size: `None` for the global pool, else the thread count.
    #[must_use]
    pub fn threads(&self) -> Threads {
        match self {
            Self::Global => None,
            Self::Inline => INLINE,
            Self::Pool(p) => NonZeroUsize::new(p.current_num_threads()),
        }
    }

    /// Run `f` with the effective per-call cap: inline when the budget or the query asks for
    /// one thread, inside the owned pool otherwise (the engine clamps `query` to its size).
    pub(crate) fn run<R: Send>(&self, query: Threads, f: impl FnOnce(Threads) -> R + Send) -> R {
        match self {
            _ if query == INLINE => f(INLINE),
            Self::Inline => f(INLINE),
            Self::Global => f(query),
            Self::Pool(p) => p.install(|| f(query)),
        }
    }
}

/// Workers for a fan-out, or `None` to run inline: `threads` caps the current rayon pool, and
/// `Some(1)` returns before rayon is touched (so it never creates the global pool).
pub(crate) fn fan_out(threads: Threads) -> Option<usize> {
    if threads == INLINE {
        return None;
    }
    let pool = rayon::current_num_threads();
    let n = threads.map_or(pool, |k| k.get().min(pool));
    (n > 1).then_some(n)
}

/// Parse a caller's thread count: `None` stays `None`, `0` is rejected.
///
/// # Errors
/// `InvalidParameter` for `Some(0)`.
pub fn threads_from(n: Option<usize>) -> Result<Threads> {
    n.map(|n| {
        NonZeroUsize::new(n).ok_or_else(|| {
            UltrafineError::InvalidParameter("threads must be at least 1".to_string())
        })
    })
    .transpose()
}
