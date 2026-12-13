//! Self-clocked read coalescer (D-050): the read-side mirror of group commit.
//!
//! A caller that finds the store idle becomes the leader: it starts one blocking task that
//! runs its query at once (no wait, no timer). Callers arriving while that scan runs queue up.
//! When the scan ends, the same blocking task pops up to `max_batch` compatible queries and
//! runs them as one `search_batch_f64` on the store's whole budget, repeating until the queue
//! is empty. One scan at a time reads the codes once for up to `max_batch` queries, so memory
//! traffic per query falls as load rises. No thread outlives the queue.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use tokio::sync::oneshot;
use ultrafine_vec::store::{SearchOptions, StoreSearchHit, VerifiedStore};
use ultrafine_vec::UltrafineError;

/// One query's outcome; `Arc` so a whole-batch failure can reach every caller.
pub(crate) type Hits = Result<Vec<StoreSearchHit>, Arc<UltrafineError>>;

struct Pending {
    query: Vec<f64>,
    opts: SearchOptions,
    tx: oneshot::Sender<Hits>,
}

impl Pending {
    /// Queries share a batch only when one `SearchOptions` serves them all: unfiltered (the
    /// only kind queued) with the same `k` and threshold. The rest of the options are fixed
    /// per store by the adapter.
    fn key(&self) -> (usize, Option<u64>) {
        (self.opts.k, self.opts.score_threshold.map(f64::to_bits))
    }
}

#[derive(Default)]
struct Queue {
    active: bool,
    pending: VecDeque<Pending>,
}

/// Scans run and queries answered by a coalescer, since it was built.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchStats {
    pub scans: u64,
    pub queries: u64,
}

pub(crate) struct Coalescer {
    queue: Mutex<Queue>,
    /// Signalled when a query is queued behind a running drain.
    arrived: Condvar,
    max_batch: usize,
    scans: AtomicU64,
    queries: AtomicU64,
}

impl Coalescer {
    pub(crate) fn new(max_batch: usize) -> Self {
        Self {
            queue: Mutex::default(),
            arrived: Condvar::new(),
            max_batch: max_batch.max(1),
            scans: AtomicU64::new(0),
            queries: AtomicU64::new(0),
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
    pub(crate) async fn search(
        self: &Arc<Self>,
        store: &Arc<VerifiedStore>,
        query: Vec<f64>,
        opts: SearchOptions,
    ) -> Option<Hits> {
        let (tx, rx) = oneshot::channel();
        let lead = {
            let mut q = self.lock();
            q.pending.push_back(Pending { query, opts, tx });
            !std::mem::replace(&mut q.active, true)
        };
        if !lead {
            self.arrived.notify_one();
        }
        if lead {
            let (this, store) = (Arc::clone(self), Arc::downgrade(store));
            // Detached: the drain must finish even if the leader's future is dropped.
            drop(tokio::task::spawn_blocking(move || this.drain(&store)));
        }
        rx.await.ok()
    }

    /// Run waves until the queue is empty, then go idle. Runs on a blocking thread.
    ///
    /// The drain holds the store only while a wave scans, and lets go before answering: once a
    /// caller has its result, the drain never keeps the store open (dropping the adapter and
    /// reopening the directory cannot race it).
    fn drain(&self, store: &Weak<VerifiedStore>) {
        let _idle_on_unwind = IdleOnUnwind(self);
        // The last wave's size and scan time.
        let mut last: Option<(usize, Duration)> = None;
        loop {
            let group = {
                let mut q = self.lock();
                // The callers just answered are likely about to ask again: wait briefly for as
                // many as the last wave had, so waves stay full instead of settling into a
                // lone scan followed by a short batch. Bounded by a quarter of a scan.
                if let Some((w, scan)) = last {
                    let want = w.min(self.max_batch);
                    if q.pending.len() < want {
                        q = self
                            .arrived
                            .wait_timeout_while(q, scan / 4, |q| q.pending.len() < want)
                            .unwrap_or_else(PoisonError::into_inner)
                            .0;
                    }
                }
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
            let (n, t0) = (group.len(), Instant::now());
            // Callers waiting keep the adapter, and so the store, alive; a group whose store
            // is gone is dropped (its callers see an error).
            let Some(strong) = store.upgrade() else {
                continue;
            };
            // A panicking search drops its senders (callers see an error); the loop goes on.
            let answers = catch_unwind(AssertUnwindSafe(|| run_group(&strong, group)));
            drop(strong);
            last = Some((n, t0.elapsed()));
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

/// Clears `active` if the drain loop unwinds, so the next caller starts a new one.
struct IdleOnUnwind<'a>(&'a Coalescer);

impl Drop for IdleOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.lock().active = false;
        }
    }
}

/// One wave's answers, in queue order, not yet sent.
fn run_group(store: &VerifiedStore, group: Vec<Pending>) -> Vec<(oneshot::Sender<Hits>, Hits)> {
    let opts = group[0].opts.clone();
    let (queries, txs): (Vec<Vec<f64>>, Vec<_>) =
        group.into_iter().map(|p| (p.query, p.tx)).unzip();
    let alone =
        |q: &[f64]| -> Hits { store.search_f64(q, &opts).map(|r| r.hits).map_err(Arc::new) };
    let results: Vec<Hits> = if queries.len() == 1 {
        vec![alone(&queries[0])]
    } else {
        match store.search_batch_f64(&queries, &opts) {
            Ok(rs) => rs.into_iter().map(|r| Ok(r.hits)).collect(),
            // One bad query (e.g. a wrong dimension) fails the batch: answer each on its own,
            // so every caller gets exactly what a lone `search_f64` returns.
            Err(_) => queries.iter().map(|q| alone(q)).collect(),
        }
    };
    txs.into_iter().zip(results).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ultrafine_vec::store::{Metric, UpsertRecordF64};

    fn store() -> Arc<VerifiedStore> {
        let s = VerifiedStore::new("u", Some(4), Metric::Cosine, None, false, false).unwrap();
        let recs = (0..50)
            .map(|i| UpsertRecordF64 {
                id: Some(format!("r{i:02}")),
                doc_id: None,
                vector: vec![1.0, f64::from(i % 7), f64::from(i % 3), 0.5],
                payload: serde_json::json!({}),
                sparse: None,
            })
            .collect();
        s.upsert_f64(recs).unwrap();
        Arc::new(s)
    }

    fn opts(k: usize) -> SearchOptions {
        SearchOptions {
            k,
            dedup_by_doc_id: true,
            ..SearchOptions::default()
        }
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

    fn alone(s: &VerifiedStore, q: &[f64], k: usize) -> Vec<String> {
        let r = s.search_f64(q, &opts(k)).unwrap();
        r.hits.into_iter().map(|h| h.id).collect()
    }

    fn ids(rx: oneshot::Receiver<Hits>) -> Result<Vec<String>, Arc<UltrafineError>> {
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
        let want: Vec<Vec<String>> = [0, 1, 3, 4].iter().map(|&i| alone(&s, &qs[i], 4)).collect();
        let got: Vec<Vec<String>> = rxs.into_iter().map(|rx| ids(rx).unwrap()).collect();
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

    #[test]
    fn an_unwinding_drain_leaves_the_coalescer_idle() {
        let c = Coalescer::new(8);
        c.lock().active = true;
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _guard = IdleOnUnwind(&c);
            panic!("scan panicked");
        }));
        assert!(r.is_err());
        assert!(!c.is_active());
        // Dropped without a panic, the guard leaves the flag alone.
        c.lock().active = true;
        drop(IdleOnUnwind(&c));
        assert!(c.is_active());
    }
}
