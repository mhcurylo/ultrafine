//! Thread control: a store-level [`ThreadBudget`] and a per-query [`Threads`] cap.
//!
//! Threads are spawned in exactly one place: [`ThreadBudget::new`] with `n > 1` builds one rayon
//! pool, once, for the store (or for every collection of a `StoreManager`). Queries never spawn
//! or join threads; they only choose how many of the budget's threads their scan may occupy.

use std::cell::Cell;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::error::{Result, UltrafineError};

/// Per-call thread cap for a scan: `None` uses every thread of the pool the call runs in,
/// `Some(k)` at most `k` of them (clamped to the pool size), and `Some(1)` runs inline on the
/// calling thread without touching rayon.
pub type Threads = Option<NonZeroUsize>;

/// `Some(1)`: run inline.
pub const INLINE: Threads = Some(NonZeroUsize::MIN);

thread_local! {
    static NO_FAN_OUT: Cell<usize> = const { Cell::new(0) };
    /// Whether this thread belongs to the pool of a [`ThreadBudget`].
    static BUDGET_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Held next to a lock that callers wait for: until it drops, this thread must not enter rayon
/// (checked in debug builds). A thread waiting for its own parallel work may run any other task
/// of the pool, also a caller's that waits for the same lock, which then never comes free.
pub(crate) struct NoFanOut(PhantomData<*const ()>);

impl NoFanOut {
    pub(crate) fn new() -> Self {
        NO_FAN_OUT.set(NO_FAN_OUT.get() + 1);
        Self(PhantomData)
    }
}

impl Drop for NoFanOut {
    fn drop(&mut self) {
        NO_FAN_OUT.set(NO_FAN_OUT.get() - 1);
    }
}

/// Process in which this crate first used rayon's global pool, or 0. `fork()` copies only the
/// calling thread: a child inherits the pool without its workers, and work sent to it never ends.
/// Rayon does not tell whether the pool runs, so a pool that the host started and this crate never
/// used is not recorded: see [`ThreadBudget::Global`].
static GLOBAL_POOL_OWNER: AtomicU32 = AtomicU32::new(0);

/// Whether this process may use the global pool; the first caller becomes its owner. Call it only
/// where rayon would start the pool: a child forked before that can still start its own.
fn owns_global_pool() -> bool {
    let pid = std::process::id();
    GLOBAL_POOL_OWNER
        .compare_exchange(0, pid, Ordering::Relaxed, Ordering::Relaxed)
        .map_or_else(|owner| owner == pid, |_| true)
}

fn assert_may_fan_out() {
    debug_assert_eq!(
        NO_FAN_OUT.get(),
        0,
        "parallel work under a lock that callers wait for"
    );
}

/// A thread pool owned by a [`ThreadBudget`], made by [`ThreadBudget::new`]. Clones share its
/// threads and are equal; two pools never are.
#[derive(Clone)]
pub struct ThreadPool {
    pool: Arc<rayon::ThreadPool>,
    /// Process that has the pool's threads; a forked child has none of them.
    owner_pid: u32,
}

impl ThreadPool {
    /// Number of threads.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }
}

impl PartialEq for ThreadPool {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pool, &other.pool)
    }
}

impl Eq for ThreadPool {}

impl std::fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ThreadPool({})", self.threads())
    }
}

/// Where a store's scans run. Cloning shares the same pool.
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum ThreadBudget {
    /// Rayon's global pool (`RAYON_NUM_THREADS`, else one thread per CPU), created lazily by
    /// rayon on the first parallel scan. A process forked after that scans on the calling thread.
    ///
    /// If the program itself starts the global pool and forks before this crate has used it, a
    /// parallel scan in the child waits forever for threads that the child does not have. Such a
    /// child must open its stores with [`Self::Inline`] or with a pool of its own from
    /// [`Self::new`], and call [`VerifiedIndex`](crate::VerifiedIndex) inside a pool that it
    /// started.
    #[default]
    Global,
    /// Every scan runs on the calling thread; no thread is ever spawned.
    Inline,
    /// A pool owned by this budget. Its threads live as long as the last clone. A process forked
    /// after the pool was built scans on the calling thread.
    Pool(ThreadPool),
}

impl std::fmt::Debug for ThreadBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Global => f.write_str("Global"),
            Self::Inline => f.write_str("Inline"),
            Self::Pool(p) => write!(f, "Pool({})", p.threads()),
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
                .start_handler(|_| BUDGET_WORKER.set(true))
                .build()
                .map(|p| {
                    Self::Pool(ThreadPool {
                        pool: Arc::new(p),
                        owner_pid: std::process::id(),
                    })
                })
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
            Self::Pool(p) => NonZeroUsize::new(p.threads()),
        }
    }

    /// Run `f` with the effective per-call cap: inline when the budget or the query asks for
    /// one thread, inside the owned pool otherwise (the engine clamps `query` to its size).
    pub(crate) fn run<R: Send>(&self, query: Threads, f: impl FnOnce(Threads) -> R + Send) -> R {
        match self {
            _ if query == INLINE => f(INLINE),
            Self::Inline => f(INLINE),
            Self::Pool(p) if p.owner_pid != std::process::id() => f(INLINE),
            Self::Global => {
                assert_may_fan_out();
                f(query)
            }
            Self::Pool(p) => {
                assert_may_fan_out();
                p.pool.install(|| f(query))
            }
        }
    }
}

/// Workers for a fan-out, or `None` to run inline: `threads` caps the current rayon pool, and
/// `Some(1)` returns before rayon is touched (so it never creates the global pool). Also `None` in
/// a forked child whose parent owns the global pool, unless a [`ThreadBudget`]'s pool runs the call.
pub(crate) fn fan_out(threads: Threads) -> Option<usize> {
    if threads == INLINE {
        return None;
    }
    assert_may_fan_out();
    // The pool of a `ThreadBudget` runs in this process (`ThreadBudget::run`). Any other thread
    // uses the global pool, or is a worker of the host's, whose pool may be the global one.
    if !BUDGET_WORKER.get() && !owns_global_pool() {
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
