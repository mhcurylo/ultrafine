//! What a power loss may leave of a recorded directory.
//!
//! The rules are POSIX's, which are weaker than those of ext4, XFS or APFS: a store that survives
//! them survives a real file system.
//!
//! - A write or truncation is durable once a sync of that file that began after it returned `Ok`.
//! - A name (a create, rename or unlink) is durable once a sync of its directory did. Syncing a
//!   file does not make its name durable. A rename is atomic.
//! - Everything else may be on disk or not, in any combination. A write may also be there in part,
//!   as zeros, or as other bytes: a file system may extend a file before its data arrives.
//! - After a sync that failed, no later sync makes the earlier writes of that file durable: Linux
//!   drops the dirty flag of the pages it could not write.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use super::Rng;
use super::sys::{Event, Log, Node, Start};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fate {
    Pending,
    /// Pending, and no later sync counts.
    Dropped,
    Durable,
}

#[derive(Clone, Debug)]
enum Data {
    Write(usize, Arc<[u8]>),
    Truncate(usize),
}

#[derive(Clone, Debug)]
struct Names {
    unset: Option<String>,
    set: Option<(String, Node)>,
}

/// A log entry of one file or directory, `at` its position in the recording.
#[derive(Clone, Debug)]
struct Change<T> {
    at: usize,
    what: T,
    fate: Fate,
}

#[derive(Clone, Debug)]
struct Item<Base, T> {
    /// The content up to change `version`, all durable.
    base: Base,
    version: usize,
    changes: Vec<Change<T>>,
}

#[derive(Clone, Debug)]
enum Entry {
    File(Item<Arc<Vec<u8>>, Data>),
    Dir(Item<BTreeMap<String, Node>, Names>),
}

/// How much of a change that is not durable reaches the disk.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Keep {
    All,
    Nothing,
    /// The first bytes of a write; the file ends there or goes on with zeros.
    Prefix(usize, bool),
    Zeros,
    Garbage,
}

pub struct Disk {
    nodes: HashMap<Node, Entry>,
}

/// A directory tree a power loss may leave.
#[derive(Clone, Debug)]
pub struct Image {
    dirs: Vec<String>,
    files: Vec<(String, Content)>,
    /// Equal for equal trees of one recording.
    pub key: u64,
    /// The changes that are not durable, and what became of them.
    pub kept: Vec<(usize, Keep)>,
}

#[derive(Clone, Debug)]
struct Content {
    base: Arc<Vec<u8>>,
    changes: Vec<(usize, Data, Keep)>,
}

impl<Base, T: Clone> Item<Base, T> {
    fn new(base: Base) -> Self {
        Self {
            base,
            version: 0,
            changes: Vec::new(),
        }
    }

    fn push(&mut self, at: usize, what: T) {
        let fate = Fate::Pending;
        self.changes.push(Change { at, what, fate });
    }

    fn synced(&mut self, upto: usize, ok: bool, mut fold: impl FnMut(&mut Base, T)) {
        for c in &mut self.changes {
            if c.at < upto && c.fate == Fate::Pending {
                c.fate = if ok { Fate::Durable } else { Fate::Dropped };
            }
        }
        let n = self
            .changes
            .iter()
            .take_while(|c| c.fate == Fate::Durable)
            .count();
        for c in self.changes.drain(..n) {
            self.version = c.at + 1;
            fold(&mut self.base, c.what);
        }
    }

    fn open(&self) -> impl Iterator<Item = &Change<T>> {
        self.changes.iter().filter(|c| c.fate != Fate::Durable)
    }
}

fn write_at(file: &mut Vec<u8>, at: usize, bytes: &[u8]) {
    if file.len() < at + bytes.len() {
        file.resize(at + bytes.len(), 0);
    }
    file[at..at + bytes.len()].copy_from_slice(bytes);
}

impl Data {
    fn apply(&self, file: &mut Vec<u8>, keep: Keep, salt: usize) {
        match (self, keep) {
            (_, Keep::Nothing) => {}
            (Data::Truncate(len), _) => file.resize(*len, 0),
            (Data::Write(at, d), Keep::All) => write_at(file, *at, d),
            (Data::Write(at, d), Keep::Prefix(n, zeros)) => {
                write_at(file, *at, &d[..n]);
                if zeros {
                    write_at(file, at + n, &vec![0; d.len() - n]);
                }
            }
            (Data::Write(at, d), Keep::Zeros) => write_at(file, *at, &vec![0; d.len()]),
            (Data::Write(at, d), Keep::Garbage) => {
                let mut rng = Rng::new(salt as u64);
                let g: Vec<u8> = d.iter().map(|_| rng.word() as u8).collect();
                write_at(file, *at, &g);
            }
        }
    }
}

impl Names {
    fn apply(self, dir: &mut BTreeMap<String, Node>) {
        if let Some(n) = self.unset {
            dir.remove(&n);
        }
        if let Some((n, node)) = self.set {
            dir.insert(n, node);
        }
    }
}

impl Disk {
    /// The disk at the start of `log`.
    pub fn new(log: &Log) -> Self {
        let nodes = log.start.iter().map(|(&n, s)| {
            let e = match s {
                Start::File(b) => Entry::File(Item::new(Arc::clone(b))),
                Start::Dir(d) => Entry::Dir(Item::new(d.clone())),
            };
            (n, e)
        });
        Self {
            nodes: nodes.collect(),
        }
    }

    fn file(&mut self, node: Node) -> &mut Item<Arc<Vec<u8>>, Data> {
        match self.nodes.get_mut(&node) {
            Some(Entry::File(f)) => f,
            e => panic!("node {node} is {e:?}, not a file"),
        }
    }

    fn names(&mut self, at: usize, dir: Node, unset: Option<String>, set: Option<(String, Node)>) {
        match self.nodes.get_mut(&dir) {
            Some(Entry::Dir(d)) => d.push(at, Names { unset, set }),
            e => panic!("node {dir} is {e:?}, not a directory"),
        }
    }

    /// Event `at` of the recording happens.
    pub fn step(&mut self, at: usize, e: &Event) {
        match e.clone() {
            Event::Create {
                dir,
                name,
                node,
                is_dir,
            } => {
                let new = if is_dir {
                    Entry::Dir(Item::new(BTreeMap::new()))
                } else {
                    Entry::File(Item::new(Arc::default()))
                };
                self.nodes.insert(node, new);
                self.names(at, dir, None, Some((name, node)));
            }
            Event::Unlink { dir, name } => self.names(at, dir, Some(name), None),
            Event::Rename { from, to, node } => {
                assert_eq!(from.0, to.0, "a rename between directories is not modelled");
                self.names(at, from.0, Some(from.1), Some((to.1, node)));
            }
            Event::Write {
                node,
                at: pos,
                data,
            } => {
                self.file(node).push(at, Data::Write(pos, data));
            }
            Event::Truncate { node, len } => self.file(node).push(at, Data::Truncate(len)),
            Event::Sync { node, upto, ok } => match self.nodes.get_mut(&node) {
                Some(Entry::File(f)) => f.synced(upto, ok, |base, d| {
                    d.apply(Arc::make_mut(base), Keep::All, 0);
                }),
                Some(Entry::Dir(d)) => d.synced(upto, ok, |base, n| n.apply(base)),
                None => panic!("sync of an unknown node"),
            },
            Event::Begin(_) | Event::End(_) => {}
        }
    }

    /// The changes that a power loss may undo, of every file and directory it may leave behind,
    /// in order, with the length of each write.
    fn open(&self) -> Vec<(usize, usize)> {
        let mut seen = BTreeSet::from([0]);
        let mut todo = vec![0];
        let mut out = Vec::new();
        while let Some(n) = todo.pop() {
            match &self.nodes[&n] {
                Entry::File(f) => out.extend(f.open().map(|c| match &c.what {
                    Data::Write(_, d) => (c.at, d.len()),
                    Data::Truncate(_) => (c.at, 0),
                })),
                Entry::Dir(d) => {
                    out.extend(d.open().map(|c| (c.at, 0)));
                    let set = d.changes.iter().filter_map(|c| c.what.set.as_ref());
                    for &next in d.base.values().chain(set.map(|(_, n)| n)) {
                        if seen.insert(next) {
                            todo.push(next);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// The tree in which each change that is not durable is kept as `keep` says.
    fn image(&self, keep: &HashMap<usize, Keep>) -> Image {
        let of = |at: usize, fate: Fate| match fate {
            Fate::Durable => Keep::All,
            _ => keep.get(&at).copied().unwrap_or(Keep::All),
        };
        let mut img = Image {
            dirs: Vec::new(),
            files: Vec::new(),
            key: 0,
            kept: keep.iter().map(|(&a, &k)| (a, k)).collect(),
        };
        img.kept.sort_unstable_by_key(|k| k.0);
        let mut h = DefaultHasher::new();
        let mut todo = vec![(String::new(), 0)];
        while let Some((path, node)) = todo.pop() {
            path.hash(&mut h);
            match &self.nodes[&node] {
                Entry::Dir(d) => {
                    let mut names = d.base.clone();
                    for c in &d.changes {
                        if of(c.at, c.fate) != Keep::Nothing {
                            c.what.clone().apply(&mut names);
                        }
                    }
                    for (name, n) in names {
                        let sep = if path.is_empty() { "" } else { "/" };
                        todo.push((format!("{path}{sep}{name}"), n));
                    }
                    img.dirs.push(path);
                }
                Entry::File(f) => {
                    let mut c = Content {
                        base: Arc::clone(&f.base),
                        changes: Vec::new(),
                    };
                    (node, f.version).hash(&mut h);
                    for x in &f.changes {
                        let k = of(x.at, x.fate);
                        if k != Keep::Nothing {
                            (x.at, k).hash(&mut h);
                            c.changes.push((x.at, x.what.clone(), k));
                        }
                    }
                    img.files.push((path, c));
                }
            }
        }
        img.key = h.finish();
        img
    }

    /// The tree if no power is lost.
    pub fn everything(&self) -> Image {
        self.image(&HashMap::new())
    }

    /// Trees that a power loss now may leave: none, all, each prefix, each single change kept or
    /// lost, all subsets of up to `2^exhaustive`, `random` random subsets, and writes torn,
    /// zeroed or garbled.
    pub fn images(&self, rng: &mut Rng, exhaustive: usize, random: usize) -> Vec<Image> {
        let open = self.open();
        let n = open.len();
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut add = |keep: &dyn Fn(usize) -> Keep| {
            let keep = open.iter().enumerate().map(|(i, c)| (c.0, keep(i)));
            let img = self.image(&keep.collect());
            if seen.insert(img.key) {
                out.push(img);
            }
        };
        let when = |b: bool| if b { Keep::All } else { Keep::Nothing };
        add(&|_| Keep::All);
        add(&|_| Keep::Nothing);
        if n <= exhaustive {
            for bits in 0..1usize << n {
                add(&|i| when(bits >> i & 1 == 1));
            }
        } else {
            // The newest changes are the ones in flight; the older ones are sampled.
            let recent = |rng: &mut Rng| match rng.below(3) {
                0 => rng.below(n),
                _ => n - 1 - rng.below(n.min(8)),
            };
            for _ in 0..random {
                let (cut, one) = (recent(rng), recent(rng));
                add(&|i| when(i < cut));
                add(&|i| when(i != one));
                add(&|i| when(i == one));
                let (seed, p) = (rng.word(), 1 + rng.below(9));
                add(&|i| when(Rng::new(seed ^ i as u64).below(10) < p));
            }
        }
        let writes: Vec<usize> = (0..n).filter(|&i| open[i].1 > 0).collect();
        for _ in 0..random.min(writes.len() * 4) {
            let w = writes[writes.len() - 1 - rng.below(writes.len().min(6))];
            let len = open[w].1;
            let part = match rng.below(4) {
                0 => Keep::Zeros,
                1 => Keep::Garbage,
                _ => {
                    let sectors = len / 512;
                    let cut = if sectors > 0 && rng.below(2) == 0 {
                        512 * (1 + rng.below(sectors))
                    } else {
                        rng.below(len)
                    };
                    Keep::Prefix(cut, rng.below(2) == 0)
                }
            };
            let others = rng.below(3);
            add(&|i| match i {
                _ if i == w => part,
                _ if others == 2 && i < w => Keep::All,
                _ => when(others == 1),
            });
        }
        out
    }
}

impl Content {
    fn bytes(&self) -> Vec<u8> {
        let mut b = self.base.to_vec();
        for (at, d, keep) in &self.changes {
            d.apply(&mut b, *keep, *at);
        }
        b
    }
}

impl Image {
    pub fn has(&self, path: &str) -> bool {
        self.files.iter().any(|f| f.0 == path)
    }

    /// Write the tree to `dir`, which does not exist.
    pub fn write_to(&self, dir: &Path) {
        let mut dirs: Vec<_> = self.dirs.iter().collect();
        dirs.sort();
        for d in dirs {
            fs::create_dir(dir.join(d)).unwrap();
        }
        for (path, c) in &self.files {
            if c.changes.is_empty() {
                fs::write(dir.join(path), &**c.base).unwrap();
            } else {
                fs::write(dir.join(path), c.bytes()).unwrap();
            }
        }
    }

    /// Panics unless `dir` holds exactly this tree.
    pub fn assert_equals(&self, dir: &Path) {
        fn walk(dir: &Path, path: &str, out: &mut BTreeMap<String, Option<Vec<u8>>>) {
            for e in fs::read_dir(dir).unwrap() {
                let e = e.unwrap();
                let name = e.file_name().into_string().unwrap();
                let p = [path, &name].join(if path.is_empty() { "" } else { "/" });
                if e.file_type().unwrap().is_dir() {
                    walk(&e.path(), &p, out);
                    out.insert(p, None);
                } else {
                    out.insert(p, Some(fs::read(e.path()).unwrap()));
                }
            }
        }
        let mut real = BTreeMap::new();
        walk(dir, "", &mut real);
        let dirs = self.dirs.iter().filter(|d| !d.is_empty());
        let mut want: BTreeMap<String, Option<Vec<u8>>> = dirs.map(|d| (d.clone(), None)).collect();
        want.extend(self.files.iter().map(|(p, c)| (p.clone(), Some(c.bytes()))));
        assert!(
            real.keys().eq(want.keys()),
            "the recording missed a call: the directory holds {:?}, the log says {:?}",
            real.keys(),
            want.keys()
        );
        for (p, b) in &want {
            assert!(real[p] == *b, "the recording missed a change of {p}");
        }
    }
}
