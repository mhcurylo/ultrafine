//! Throwaway: heap bytes and clone time of the keyword index's map at 1M unique 36-byte keys (D-071).
use roaring::RoaringBitmap; use std::alloc::*; use std::collections::HashMap; use std::sync::atomic::{AtomicUsize, Ordering::Relaxed}; use std::time::Instant;
struct A; static B: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for A { unsafe fn alloc(&self, l: Layout) -> *mut u8 { B.fetch_add(l.size(), Relaxed); unsafe { System.alloc(l) } } unsafe fn dealloc(&self, p: *mut u8, l: Layout) { B.fetch_sub(l.size(), Relaxed); unsafe { System.dealloc(p, l) } } }
#[global_allocator] static G: A = A;
fn main() { let n = 1_000_000u32; let b0 = B.load(Relaxed); let mut m: HashMap<String, RoaringBitmap> = HashMap::new();
    for i in 0..n { m.entry(format!("{:08x}-0000-4000-8000-{:012x}", i.wrapping_mul(2654435761), i)).or_default().insert(i); }
    let by = B.load(Relaxed) - b0; let t = Instant::now(); let c = m.clone(); let cl = t.elapsed(); println!("{} keys: {:.0} B/key, {:.0} MB; clone {:.0} ms", c.len(), by as f64 / n as f64, by as f64 / 1e6, cl.as_secs_f64() * 1e3); }
