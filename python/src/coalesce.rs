//! Concurrent unfiltered searches of one store share `search_batch` scans.
//!
//! A caller that finds the store idle leads: it scans at once on its own thread. Callers that
//! arrive meanwhile queue. When a leader has answered its group, the first queued caller leads the
//! next scan, over itself and up to `MAX_BATCH - 1` queued searches with the same options. One scan
//! runs at a time and reads the codes once for the whole group. No caller waits for a batch to
//! fill, leads twice or scans a group without its own query, and no thread is started.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use ultrafine_vec::{Result, SearchOptions, StoreSearchResult, UltrafineError, VerifiedStore};

/// Queries per scan.
const MAX_BATCH: usize = 8;

/// What a queued caller is woken for.
enum Turn {
    /// Lead the next scan; the caller's own query is at the front of the queue.
    Lead,
    Done(Result<StoreSearchResult>),
}

struct Waiting {
    query: Vec<f64>,
    opts: SearchOptions,
    tx: SyncSender<Turn>,
}

#[derive(Default)]
struct Queue {
    /// A caller leads. While `false`, `waiting` is empty.
    active: bool,
    waiting: VecDeque<Waiting>,
}

pub(super) struct Coalescer {
    /// Process whose callers use `queue`. `fork()` copies a queue as it is, possibly locked or with
    /// a leader that the child does not have.
    owner_pid: u32,
    queue: Mutex<Queue>,
    scans: AtomicU64,
    queries: AtomicU64,
    /// The coalescer of a child forked from `owner_pid`; only ever set in that child.
    child: OnceLock<Box<Coalescer>>,
}

impl Coalescer {
    pub(super) fn new() -> Self {
        Self {
            owner_pid: std::process::id(),
            queue: Mutex::default(),
            scans: AtomicU64::new(0),
            queries: AtomicU64::new(0),
            child: OnceLock::new(),
        }
    }

    /// This process's coalescer.
    fn current(&self) -> &Self {
        let pid = std::process::id();
        let mut c = self;
        while c.owner_pid != pid {
            c = c.child.get_or_init(|| Box::new(Self::new()));
        }
        c
    }

    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a shared scan is running.
    pub(super) fn is_active(&self) -> bool {
        self.current().lock().active
    }

    /// Scans led in this process, and the queries they answered.
    pub(super) fn stats(&self) -> (u64, u64) {
        let c = self.current();
        (
            c.scans.load(Ordering::Relaxed),
            c.queries.load(Ordering::Relaxed),
        )
    }

    /// The answer of `store.search(&query, &opts)`. `query` has the store's dimension and `opts`
    /// neither a filter nor allowed ids. The scan starts after this call does, so it sees every
    /// write that returned before.
    pub(super) fn search(
        &self,
        store: &VerifiedStore,
        query: Vec<f64>,
        opts: SearchOptions,
    ) -> Result<StoreSearchResult> {
        let this = self.current();
        // Room for `Lead` and `Done`: a sender never blocks.
        let (tx, rx) = sync_channel(2);
        let first = {
            let mut q = this.lock();
            q.waiting.push_back(Waiting { query, opts, tx });
            !std::mem::replace(&mut q.active, true)
        };
        let mut turn = if first { Ok(Turn::Lead) } else { rx.recv() };
        if matches!(turn, Ok(Turn::Lead)) {
            this.lead(store);
            turn = rx.recv();
        }
        match turn {
            Ok(Turn::Done(res)) => res,
            _ => Err(UltrafineError::Internal(
                "a shared scan ended without an answer".to_owned(),
            )),
        }
    }

    fn lead(&self, store: &VerifiedStore) {
        let _hand_over = HandOver(self);
        let group = next_group(&mut self.lock().waiting);
        self.scans.fetch_add(1, Ordering::Relaxed);
        self.queries
            .fetch_add(group.len() as u64, Ordering::Relaxed);
        answer(store, group);
    }
}

/// Wakes the first queued caller to lead, or marks the store idle; also when the leader unwinds.
struct HandOver<'a>(&'a Coalescer);

impl Drop for HandOver<'_> {
    fn drop(&mut self) {
        let mut q = self.0.lock();
        while let Some(next) = q.waiting.front() {
            if next.tx.send(Turn::Lead).is_ok() {
                return;
            }
            q.waiting.pop_front();
        }
        q.active = false;
    }
}

/// The first queued search and up to `MAX_BATCH - 1` others with its options, in arrival order. The
/// rest keep their order.
fn next_group(waiting: &mut VecDeque<Waiting>) -> Vec<Waiting> {
    let mut group: Vec<Waiting> = waiting.pop_front().into_iter().collect();
    let mut i = 0;
    while group.len() < MAX_BATCH && i < waiting.len() {
        if same_options(&group[0].opts, &waiting[i].opts) {
            group.extend(waiting.remove(i));
        } else {
            i += 1;
        }
    }
    group
}

/// Whether one scan can answer both searches. Compares every option that an unfiltered search
/// without `threads` can set: a field missing here would give a caller another caller's answer.
fn same_options(a: &SearchOptions, b: &SearchOptions) -> bool {
    a.k == b.k
        && a.score_threshold.map(f64::to_bits) == b.score_threshold.map(f64::to_bits)
        && a.threshold_on_raw == b.threshold_on_raw
        && a.dedup_by_doc_id == b.dedup_by_doc_id
        && a.ties == b.ties
        && a.with_payload == b.with_payload
}

/// Sends every caller of `group` what a search of its own returns.
fn answer(store: &VerifiedStore, group: Vec<Waiting>) {
    if let [first, _, ..] = group.as_slice() {
        let queries: Vec<f64> = group.iter().flat_map(|w| &w.query).copied().collect();
        let res = catch_unwind(AssertUnwindSafe(|| {
            store.search_batch(&queries, first.query.len(), &first.opts)
        }));
        if let Ok(Ok(rows)) = res
            && rows.len() == group.len()
        {
            for (w, row) in group.into_iter().zip(rows) {
                let _ = w.tx.send(Turn::Done(Ok(row)));
            }
            return;
        }
    }
    // A failed batch does not say whose query failed it.
    for w in group {
        let res = catch_unwind(AssertUnwindSafe(|| store.search(&w.query, &w.opts)))
            .unwrap_or_else(|p| Err(crate::errors::panic_to_error(p)));
        let _ = w.tx.send(Turn::Done(res));
    }
}
