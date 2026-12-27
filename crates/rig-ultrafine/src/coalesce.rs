//! Self-clocked read coalescer: the read-side mirror of group commit.
//!
//! A caller that finds the store idle becomes the leader: it starts one blocking task that
//! runs its query at once (no wait, no timer). Callers arriving while that scan runs queue up.
//! When the scan ends, the same blocking task pops up to `max_batch` compatible queries and
//! runs them as one `search_batch` on the store's whole budget, repeating until the queue
//! is empty. One scan at a time reads the codes once for up to `max_batch` queries, so memory
//! traffic per query falls as load rises. No thread outlives the queue.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use rig_core::vector_store::VectorStoreError;
use tokio::sync::oneshot;
use ultrafine_vec::UltrafineError;
use ultrafine_vec::{INLINE, SearchOptions, StoreSearchHit, Threads, VerifiedStore};

/// One query's outcome; `Arc` so a whole-batch failure can reach every caller.
pub(crate) type Hits = Result<Vec<StoreSearchHit>, Arc<UltrafineError>>;

struct Pending {
    query: Vec<f64>,
    opts: SearchOptions,
    tx: oneshot::Sender<Hits>,
}

impl Pending {
    /// Queries share a batch only when one `SearchOptions` serves them all: the same `k`,
    /// threshold, `with_payload` and thread cap. Each coalescer holds one filter (none, or one
    /// per-filter coalescer in the adapter); the rest of the options are fixed per store by the
    /// adapter.
    fn key(&self) -> (usize, Option<u64>, bool, Threads) {
        (
            self.opts.k,
            self.opts.score_threshold.map(f64::to_bits),
            self.opts.with_payload,
            self.opts.threads,
        )
    }
}

#[derive(Default)]
struct Queue {
    active: bool,
    pending: VecDeque<Pending>,
}

/// Scans run and queries answered by a coalescer, since it was built.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BatchStats {
    /// `search_batch` calls made.
    pub scans: u64,
    /// Queries answered by those calls.
    pub queries: u64,
}

pub(crate) struct Coalescer {
    queue: Mutex<Queue>,
    max_batch: usize,
    /// When set (filtered coalescers), each wave runs `INLINE` if this coalescer is active when
    /// the wave starts, and on the store's thread budget otherwise.
    yield_to: Option<Arc<Coalescer>>,
    scans: AtomicU64,
    queries: AtomicU64,
}

impl Coalescer {
    pub(crate) fn new(max_batch: usize) -> Self {
        Self {
            queue: Mutex::default(),
            max_batch: max_batch.max(1),
            yield_to: None,
            scans: AtomicU64::new(0),
            queries: AtomicU64::new(0),
        }
    }

    pub(crate) fn yielding_to(max_batch: usize, other: Arc<Coalescer>) -> Self {
        Self {
            yield_to: Some(other),
            ..Self::new(max_batch)
        }
    }

    pub(crate) fn stats(&self) -> BatchStats {
        BatchStats {
            scans: self.scans.load(Ordering::Relaxed),
            queries: self.queries.load(Ordering::Relaxed),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A scan is running (filtered queries then run on one thread beside it).
    pub(crate) fn is_active(&self) -> bool {
        self.lock().active
    }

    /// Queue `query`, start the drain loop if the store was idle, and wait for the result.
    ///
    /// # Errors
    /// `VectorStoreError::DatastoreError`: the search failed, or it panicked or its runtime shut
    /// down and left no answer.
    ///
    /// # Panics
    /// Outside a Tokio runtime.
    pub(crate) async fn search(
        self: &Arc<Self>,
        store: &Arc<VerifiedStore>,
        query: Vec<f64>,
        opts: SearchOptions,
    ) -> Result<Vec<StoreSearchHit>, VectorStoreError> {
        let (tx, rx) = oneshot::channel();
        let lead = {
            let mut q = self.lock();
            q.pending.push_back(Pending { query, opts, tx });
            !std::mem::replace(&mut q.active, true)
        };
        if lead {
            let (lead, store) = (Lead::new(Arc::clone(self)), Arc::downgrade(store));
            // Detached: the drain must finish even if the leader's future is dropped. A runtime
            // that shuts down drops the closure without running it, and so does the panic of
            // `spawn_blocking` outside a runtime: `lead` then ends the wait of every caller.
            drop(tokio::task::spawn_blocking(move || lead.drain(&store)));
        }
        rx.await
            .map_err(|_| std::io::Error::other("coalesced search dropped its result"))
            .map_err(VectorStoreError::datastore)?
            .map_err(VectorStoreError::datastore)
    }

    /// Run waves until the queue is empty, then go idle. Runs on a blocking thread.
    ///
    /// The drain holds the store only while a wave scans, and lets go before answering: once a
    /// caller has its result, the drain never keeps the store open (dropping the adapter and
    /// reopening the directory cannot race it).
    fn drain(&self, store: &Weak<VerifiedStore>) {
        loop {
            // No wait for stragglers: a wave starts as soon as the last one ends, with whatever
            // is queued (a quarter-scan wait increased p99 at 80% load on x86).
            let group = {
                let mut q = self.lock();
                q.pending.retain(|p| !p.tx.is_closed());
                if q.pending.is_empty() {
                    q.active = false;
                    return;
                }
                self.pop_group(&mut q.pending)
            };
            self.scans.fetch_add(1, Ordering::Relaxed);
            self.queries
                .fetch_add(group.len() as u64, Ordering::Relaxed);
            // Callers waiting keep the adapter, and so the store, alive; a group whose store
            // is gone is dropped (its callers see an error).
            let Some(strong) = store.upgrade() else {
                continue;
            };
            // A panicking search drops its senders (callers see an error); the loop goes on.
            let inline = self.yield_to.as_deref().is_some_and(Self::is_active);
            let answers = catch_unwind(AssertUnwindSafe(|| run_group(&strong, group, inline)));
            drop(strong);
            for (tx, r) in answers.into_iter().flatten() {
                let _ = tx.send(r);
            }
        }
    }

    /// Up to `max_batch` queries compatible with the front one, in arrival order; the others
    /// stay queued, in order, for a later wave.
    fn pop_group(&self, pending: &mut VecDeque<Pending>) -> Vec<Pending> {
        let key = pending.front().map(Pending::key);
        let mut group = Vec::new();
        let mut rest = VecDeque::with_capacity(pending.len());
        for p in pending.drain(..) {
            if group.len() < self.max_batch && Some(p.key()) == key {
                group.push(p);
            } else {
                rest.push_back(p);
            }
        }
        *pending = rest;
        group
    }
}

/// The duty to drain a coalescer whose `active` this caller set. Dropped before a drain has
/// ended by itself, it goes idle, so that the next caller starts a new drain, and drops the
/// queued queries, so that their callers get an error.
struct Lead {
    coalescer: Arc<Coalescer>,
    drained: bool,
}

impl Lead {
    fn new(coalescer: Arc<Coalescer>) -> Self {
        Self {
            coalescer,
            drained: false,
        }
    }

    fn drain(mut self, store: &Weak<VerifiedStore>) {
        self.coalescer.drain(store);
        // `active` may be another caller's by now.
        self.drained = true;
    }
}

impl Drop for Lead {
    fn drop(&mut self) {
        if !self.drained {
            let mut q = self.coalescer.lock();
            q.active = false;
            let queued = std::mem::take(&mut q.pending);
            // Dropping a sender wakes its caller: not under the lock.
            drop(q);
            drop(queued);
        }
    }
}

/// One wave's answers, in queue order, not yet sent.
fn run_group(
    store: &VerifiedStore,
    group: Vec<Pending>,
    inline: bool,
) -> Vec<(oneshot::Sender<Hits>, Hits)> {
    let mut opts = group[0].opts.clone();
    if inline {
        opts.threads = INLINE;
    }
    let (queries, txs): (Vec<Vec<f64>>, Vec<_>) =
        group.into_iter().map(|p| (p.query, p.tx)).unzip();
    let alone = |q: &[f64]| -> Hits { store.search(q, &opts).map(|r| r.hits).map_err(Arc::new) };
    let results: Vec<Hits> = if queries.len() == 1 {
        vec![alone(&queries[0])]
    } else {
        let dim = queries[0].len();
        let same_width = dim > 0 && queries.iter().all(|q| q.len() == dim);
        match same_width.then(|| store.search_batch(&queries.concat(), dim, &opts)) {
            Some(Ok(rs)) if rs.len() == queries.len() => {
                rs.into_iter().map(|r| Ok(r.hits)).collect()
            }
            // Empty queries, rows of different widths, or one bad query (a wrong dimension, a NaN)
            // skip or fail the batch: answer each on its own, so every caller gets what a lone
            // `search` returns.
            _ => queries.iter().map(|q| alone(q)).collect(),
        }
    };
    debug_assert_eq!(results.len(), txs.len());
    txs.into_iter().zip(results).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::oneshot::error::TryRecvError;
    use ultrafine_vec::RecordId;
    use ultrafine_vec::{Metric, UpsertRecord};

    fn store() -> Arc<VerifiedStore> {
        let s = VerifiedStore::options()
            .name("u")
            .dim(4)
            .metric(Metric::Cosine)
            .in_memory()
            .unwrap();
        let recs = (0..50)
            .map(|i| {
                UpsertRecord::<f64>::new(vec![1.0, f64::from(i % 7), f64::from(i % 3), 0.5])
                    .with_id(i as u64)
                    .with_payload(ultrafine_vec::payload!({"i": i}))
            })
            .collect();
        s.upsert(recs).unwrap();
        Arc::new(s)
    }

    fn opts(k: usize) -> SearchOptions {
        SearchOptions::default()
            .with_k(k)
            .with_dedup_by_doc_id(true)
    }

    /// Queue `(query, k)` entries by hand on an active coalescer.
    fn queued(c: &Coalescer, items: Vec<(Vec<f64>, usize)>) -> Vec<oneshot::Receiver<Hits>> {
        let mut q = c.lock();
        q.active = true;
        items
            .into_iter()
            .map(|(query, k)| {
                let (tx, rx) = oneshot::channel();
                q.pending.push_back(Pending {
                    query,
                    opts: opts(k),
                    tx,
                });
                rx
            })
            .collect()
    }

    fn alone(s: &VerifiedStore, q: &[f64], k: usize) -> Vec<RecordId> {
        let r = s.search(q, &opts(k)).unwrap();
        r.hits.into_iter().map(|h| h.id).collect()
    }

    fn ids(rx: oneshot::Receiver<Hits>) -> Result<Vec<RecordId>, Arc<UltrafineError>> {
        rx.blocking_recv()
            .unwrap()
            .map(|h| h.into_iter().map(|h| h.id).collect())
    }

    #[test]
    fn groups_by_key_in_order_and_caps_the_batch() {
        let c = Coalescer::new(2);
        let q = |x: f64| vec![x, 1.0, 0.0, 0.0];
        let rxs = queued(
            &c,
            vec![
                (q(1.0), 3),
                (q(2.0), 5),
                (q(3.0), 3),
                (q(4.0), 3),
                (q(5.0), 5),
            ],
        );
        let group = c.pop_group(&mut c.lock().pending);
        let left: Vec<usize> = c.lock().pending.iter().map(|p| p.opts.k).collect();
        assert_eq!(
            group.iter().map(|p| p.query[0]).collect::<Vec<_>>(),
            [1.0, 3.0]
        );
        assert_eq!(left, [5, 3, 5]);
        drop((group, rxs));
    }

    #[test]
    fn drain_answers_batches_skips_closed_and_goes_idle() {
        let s = store();
        let c = Coalescer::new(8);
        let qs: Vec<Vec<f64>> = (0..5).map(|i| vec![1.0, f64::from(i), 0.5, 0.0]).collect();
        let mut rxs = queued(&c, qs.iter().map(|q| (q.clone(), 4)).collect());
        let closed = rxs.remove(2); // a caller that gave up
        drop(closed);
        c.drain(&Arc::downgrade(&s));
        assert!(!c.is_active());
        assert!(c.lock().pending.is_empty());
        assert_eq!(
            c.stats(),
            BatchStats {
                scans: 1,
                queries: 4
            }
        );
        let want: Vec<Vec<RecordId>> = [0, 1, 3, 4].iter().map(|&i| alone(&s, &qs[i], 4)).collect();
        let got: Vec<Vec<RecordId>> = rxs.into_iter().map(|rx| ids(rx).unwrap()).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn a_bad_query_fails_alone_and_the_rest_of_its_batch_answers() {
        let s = store();
        let c = Coalescer::new(8);
        let good = vec![1.0, 2.0, 0.5, 0.0];
        let rxs = queued(
            &c,
            vec![(good.clone(), 4), (vec![1.0; 3], 4), (good.clone(), 4)],
        );
        c.drain(&Arc::downgrade(&s));
        let mut res = rxs.into_iter().map(ids);
        assert_eq!(res.next().unwrap().unwrap(), alone(&s, &good, 4));
        assert!(matches!(
            *res.next().unwrap().unwrap_err(),
            UltrafineError::DimMismatch { .. }
        ));
        assert_eq!(res.next().unwrap().unwrap(), alone(&s, &good, 4));
    }

    #[test]
    fn a_lone_bad_query_gets_its_error() {
        let s = store();
        let c = Coalescer::new(8);
        let rxs = queued(&c, vec![(vec![1.0; 3], 4)]);
        c.drain(&Arc::downgrade(&s));
        assert!(ids(rxs.into_iter().next().unwrap()).is_err());
    }

    #[test]
    fn a_drain_whose_store_is_gone_drops_its_callers_and_goes_idle() {
        let s = store();
        let weak = Arc::downgrade(&s);
        drop(s);
        let c = Coalescer::new(8);
        let rxs = queued(&c, vec![(vec![1.0, 2.0, 0.5, 0.0], 4)]);
        c.drain(&weak);
        assert!(!c.is_active());
        assert!(rxs.into_iter().all(|rx| rx.blocking_recv().is_err()));
    }

    /// A search that gets no answer returns an error; it does not wait or panic.
    #[tokio::test]
    async fn a_search_without_an_answer_is_an_error() {
        let s = store();
        let c = Arc::new(Coalescer::new(8));
        c.lock().active = true; // as if another caller's drain ran
        let search = c.search(&s, vec![1.0, 2.0, 0.5, 0.0], opts(4));
        // `join!` polls in order: the query is queued before it is dropped here.
        let drop_it = async { drop(c.lock().pending.pop_front().unwrap()) };
        let (res, ()) = tokio::join!(search, drop_it);
        let e = res.unwrap_err();
        assert!(matches!(e, VectorStoreError::DatastoreError(_)), "{e:?}");
    }

    /// The drain lets go of the store before it answers: a caller that has its result holds
    /// the last strong reference.
    #[test]
    fn answered_callers_find_the_store_released() {
        let s = store();
        let c = Coalescer::new(8);
        let rxs = queued(&c, vec![(vec![1.0, 2.0, 0.5, 0.0], 4)]);
        let weak = Arc::downgrade(&s);
        std::thread::scope(|sc| {
            sc.spawn(|| c.drain(&weak));
            for rx in rxs {
                rx.blocking_recv().unwrap().unwrap();
                assert_eq!(Arc::strong_count(&s), 1);
            }
        });
    }

    /// A drain that unwinds, here with the queue locked (which poisons the mutex), goes idle and
    /// fails the callers in the queue.
    #[test]
    fn an_unwinding_drain_goes_idle_and_fails_its_callers() {
        let c = Arc::new(Coalescer::new(8));
        let rxs = queued(&c, vec![(vec![1.0; 4], 4), (vec![2.0; 4], 3)]);
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _lead = Lead::new(Arc::clone(&c));
            let _queue = c.lock();
            panic!("the drain panicked");
        }));
        assert!(r.is_err());
        assert!(c.queue.is_poisoned());
        assert!(!c.is_active());
        for mut rx in rxs {
            assert!(matches!(rx.try_recv(), Err(TryRecvError::Closed)));
        }
    }

    /// A drain that ended by itself leaves `active` to the caller that set it since.
    #[test]
    fn a_finished_drain_leaves_the_next_one_alone() {
        let (s, c) = (store(), Arc::new(Coalescer::new(8)));
        c.lock().active = true;
        let mut lead = Lead::new(Arc::clone(&c));
        c.drain(&Arc::downgrade(&s));
        lead.drained = true;
        let _rxs = queued(&c, vec![(vec![1.0; 4], 4)]);
        drop(lead);
        assert!(c.is_active());
        assert_eq!(c.lock().pending.len(), 1);
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
    }

    /// A search on a healthy runtime answers; one that hangs fails here.
    fn assert_answers(c: &Arc<Coalescer>, s: &Arc<VerifiedStore>) {
        assert!(!c.is_active());
        let q = vec![1.0, 2.0, 0.5, 0.0];
        let limit = std::time::Duration::from_secs(20);
        let hits = runtime()
            .block_on(async { tokio::time::timeout(limit, c.search(s, q.clone(), opts(4))).await })
            .expect("the coalescer hangs")
            .unwrap();
        let ids: Vec<RecordId> = hits.into_iter().map(|h| h.id).collect();
        assert_eq!(ids, alone(s, &q, 4));
    }

    /// A search that reaches a runtime which has shut down gets an error; a later search on
    /// another runtime answers.
    #[test]
    fn a_runtime_that_shut_down_does_not_block_later_searches() {
        let (s, c) = (store(), Arc::new(Coalescer::new(8)));
        let rt = runtime();
        let handle = rt.handle().clone();
        rt.shutdown_background();
        for _ in 0..2 {
            let _entered = handle.enter();
            let search = c.search(&s, vec![1.0, 2.0, 0.5, 0.0], opts(4));
            let e = futures::executor::block_on(search).unwrap_err();
            assert!(matches!(e, VectorStoreError::DatastoreError(_)), "{e:?}");
        }
        assert_answers(&c, &s);
    }

    /// The runtime shuts down while a drain waits for a blocking thread and a second caller for
    /// the drain: neither waits forever (tokio runs the drain or drops it), nor does a later
    /// search.
    #[test]
    fn a_shutdown_with_the_drain_queued_ends_every_wait() {
        let (s, c) = (store(), Arc::new(Coalescer::new(8)));
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        drop(rt.spawn_blocking(move || blocked.recv()));
        let handle = rt.handle().clone();
        let search = |k| Box::pin(c.search(&s, vec![1.0, 2.0, 0.5, 0.0], opts(k)));
        let (mut first, mut second) = (search(4), search(3));
        futures::executor::block_on(async {
            let _entered = handle.enter();
            assert!(futures::poll!(&mut first).is_pending());
            assert!(futures::poll!(&mut second).is_pending());
        });
        assert_eq!(c.lock().pending.len(), 2);
        rt.shutdown_background();
        release.send(()).unwrap();
        for (k, r) in [(4, first), (3, second)] {
            match futures::executor::block_on(r) {
                Ok(hits) => assert_eq!(hits.len(), k),
                Err(e) => assert!(matches!(e, VectorStoreError::DatastoreError(_)), "{e:?}"),
            }
        }
        while c.is_active() {
            std::thread::yield_now(); // a drain that answered goes idle just after
        }
        assert_answers(&c, &s);
    }

    /// `spawn_blocking` panics outside a runtime: that caller's fault stays its own.
    #[test]
    fn a_search_outside_a_runtime_does_not_block_later_searches() {
        let (s, c) = (store(), Arc::new(Coalescer::new(8)));
        let r = catch_unwind(AssertUnwindSafe(|| {
            let search = c.search(&s, vec![1.0, 2.0, 0.5, 0.0], opts(4));
            futures::executor::block_on(search).is_ok()
        }));
        assert!(r.is_err());
        assert_answers(&c, &s);
    }

    /// Queries that differ in one option each, all in the queue at once: every caller gets what a
    /// lone search with its own options returns, and only equal options share a wave.
    #[test]
    fn a_wave_never_mixes_options() {
        let s = store();
        let c = Coalescer::new(64);
        let base = || opts(4).with_payload(true);
        let variants = [
            base(),
            base().with_payload(false),
            base().with_k(7),
            base().with_score_threshold(Some(0.9)),
            base().with_score_threshold(Some(0.8)),
            base().with_threads(ultrafine_vec::INLINE),
        ];
        let mut asked = Vec::new();
        for round in 0..3 {
            for o in &variants {
                let (tx, rx) = oneshot::channel();
                let query = vec![1.0, f64::from(round), 0.5, 0.0];
                let (q, o) = (query.clone(), o.clone());
                asked.push((q, o.clone(), rx));
                c.lock().pending.push_back(Pending { query, opts: o, tx });
            }
        }
        c.lock().active = true;
        c.drain(&Arc::downgrade(&s));
        let (scans, queries) = (variants.len() as u64, asked.len() as u64);
        assert_eq!(c.stats(), BatchStats { scans, queries });
        for (q, o, rx) in asked {
            let got = rx.blocking_recv().unwrap().unwrap();
            assert_eq!(got, s.search(&q, &o).unwrap().hits, "{o:?}");
            assert!(got.iter().all(|h| h.payload.is_some() == o.with_payload));
        }
    }

    /// A filtered coalescer decides `INLINE` vs full budget when a wave starts, so toggling the
    /// unfiltered batcher mid-burst does not split the burst into two scans.
    #[test]
    fn a_yielding_wave_keeps_bursts_together_and_decides_inline_at_wave_start() {
        let s = store();
        let batcher = Arc::new(Coalescer::new(8));
        let filtered = Coalescer::yielding_to(64, Arc::clone(&batcher));
        let qs: Vec<Vec<f64>> = (0..4).map(|i| vec![1.0, f64::from(i), 0.5, 0.0]).collect();
        let mut rxs = Vec::new();
        {
            let mut q = filtered.lock();
            q.active = true;
            for (i, query) in qs.iter().enumerate() {
                batcher.lock().active = i % 2 == 1;
                let (tx, rx) = oneshot::channel();
                q.pending.push_back(Pending {
                    query: query.clone(),
                    opts: opts(4),
                    tx,
                });
                rxs.push(rx);
            }
        }
        // Wave 1 starts while `batcher` is active (`inline = true`): all 4 stay in one scan.
        batcher.lock().active = true;
        filtered.drain(&Arc::downgrade(&s));
        assert_eq!(
            filtered.stats(),
            BatchStats {
                scans: 1,
                queries: 4
            }
        );
        for (q, rx) in qs.iter().zip(rxs) {
            assert_eq!(ids(rx).unwrap(), alone(&s, q, 4));
        }

        // Wave 2 starts while `batcher` is idle (`inline = false`).
        batcher.lock().active = false;
        let rxs = queued(&filtered, vec![(qs[0].clone(), 4), (qs[1].clone(), 4)]);
        filtered.drain(&Arc::downgrade(&s));
        assert_eq!(
            filtered.stats(),
            BatchStats {
                scans: 2,
                queries: 6
            }
        );
        for (q, rx) in qs.iter().take(2).zip(rxs) {
            assert_eq!(ids(rx).unwrap(), alone(&s, q, 4));
        }
    }
}
