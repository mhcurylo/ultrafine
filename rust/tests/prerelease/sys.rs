//! The file system calls of this process, recorded and made to fail.
//!
//! This binary defines `write`, `fsync`, `rename` and the other calls that change files. The
//! standard library is linked statically, so its calls bind to these definitions, which reach the
//! C library through `dlsym(RTLD_NEXT)`. While a [`Recording`] is active, a call on a file or
//! directory under its root is logged in the order it took effect, can be failed, and, if it is a
//! sync, is logged instead of executed. Every other call passes through.
//!
//! What this layer does not see (`writev`, `copy_file_range`, a writable mapping) would make the
//! log differ from the directory: [`Recording::stop`] compares the two.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs;
use std::mem::MaybeUninit;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// A file or directory of a recording. The root is `0`.
pub type Node = usize;

#[derive(Clone, Debug)]
pub enum Event {
    /// `name` in `dir` is a file or directory made by this call.
    Create {
        dir: Node,
        name: String,
        node: Node,
        is_dir: bool,
    },
    Unlink {
        dir: Node,
        name: String,
    },
    Rename {
        from: (Node, String),
        to: (Node, String),
        node: Node,
    },
    Write {
        node: Node,
        at: usize,
        data: Arc<[u8]>,
    },
    Truncate {
        node: Node,
        len: usize,
    },
    /// A sync of `node` that began when the log held `upto` events. `ok` is what it returned.
    Sync {
        node: Node,
        upto: usize,
        ok: bool,
    },
    /// Placed by the test: call `0` begins or has returned.
    Begin(usize),
    End(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Create,
    Mkdir,
    Write,
    Truncate,
    SyncFile,
    SyncDir,
    Rename,
    Unlink,
}

/// A recorded call that a [`Fault`] can hit: its kind, and the name of the file (the new name
/// of a rename).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Call {
    pub kind: Kind,
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// The call does nothing.
    Fail,
    /// A write puts down half its bytes first. Other calls: as `Fail`.
    Short,
    /// The call takes effect and still reports the error. A sync: as `Fail`.
    AfterEffect,
}

#[derive(Clone, Copy, Debug)]
pub struct Fault {
    /// The number of the recorded call that fails.
    pub at: usize,
    pub errno: c_int,
    pub how: How,
    /// Every later call of the same kind fails too, as on a full or dead disk.
    pub sticky: bool,
}

#[derive(Clone, Debug)]
pub enum Start {
    File(Arc<Vec<u8>>),
    Dir(BTreeMap<String, Node>),
}

/// The tree a recording began with, all of it durable, and what happened to it.
#[derive(Clone, Debug, Default)]
pub struct Log {
    pub start: HashMap<Node, Start>,
    pub events: Vec<Event>,
    pub calls: Vec<Call>,
}

struct State {
    ids: HashMap<(u64, u64), Node>,
    names: Vec<String>,
    log: Log,
    fault: Option<Fault>,
    /// The kind of a sticky fault that fired.
    failing: Option<Kind>,
    sync_delay: Duration,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);

thread_local! {
    static IN_HOOK: Cell<usize> = const { Cell::new(0) };
}

struct ReentryGuard(bool);

impl ReentryGuard {
    fn enter() -> Self {
        let entered = IN_HOOK.try_with(|depth| depth.set(depth.get() + 1)).is_ok();
        Self(entered)
    }

    fn try_enter() -> Option<Self> {
        IN_HOOK
            .try_with(|depth| {
                let d = depth.get();
                if d > 0 {
                    None
                } else {
                    depth.set(1);
                    Some(Self(true))
                }
            })
            .ok()
            .flatten()
    }
}

impl Drop for ReentryGuard {
    fn drop(&mut self) {
        if self.0 {
            let _ = IN_HOOK.try_with(|depth| depth.set(depth.get() - 1));
        }
    }
}

/// Holds `STATE` while suppressing recursive syscall interception on the calling thread (e.g. a
/// panic writing to stderr while `STATE` is locked). Field order unlocks `STATE` before clearing
/// the re-entrancy depth.
struct StateGuard {
    guard: MutexGuard<'static, Option<State>>,
    _reentry: ReentryGuard,
}

impl std::ops::Deref for StateGuard {
    type Target = Option<State>;

    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for StateGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

fn state() -> StateGuard {
    let _reentry = ReentryGuard::enter();
    let guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    StateGuard { guard, _reentry }
}

/// Records calls under one directory until it is stopped or dropped.
pub struct Recording {
    root: PathBuf,
}

impl Recording {
    /// Track `root`, whose present content counts as durable.
    pub fn start(root: &Path) -> Self {
        let root = root.canonicalize().unwrap();
        let mut st = State {
            ids: HashMap::new(),
            names: Vec::new(),
            log: Log::default(),
            fault: None,
            failing: None,
            sync_delay: Duration::ZERO,
        };
        st.adopt(&root, "");
        let old = state().replace(st);
        assert!(old.is_none(), "one recording at a time");
        ACTIVE.store(true, Ordering::SeqCst);
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn begin(&self, op: usize) {
        self.with(|s| s.log.events.push(Event::Begin(op)));
    }

    pub fn end(&self, op: usize) {
        self.with(|s| s.log.events.push(Event::End(op)));
    }

    /// How many events and calls have been logged.
    pub fn len(&self) -> (usize, usize) {
        self.with(|s| (s.log.events.len(), s.log.calls.len()))
    }

    pub fn fail(&self, fault: Option<Fault>) {
        self.with(|s| {
            s.fault = fault;
            s.failing = None;
        });
    }

    /// Every sync takes this long, so that calls of other threads fall inside it.
    pub fn sync_delay(&self, d: Duration) {
        self.with(|s| s.sync_delay = d);
    }

    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        f(state().as_mut().expect("a recording is active"))
    }

    /// End the recording. Panics if the directory holds anything but what the log says.
    pub fn stop(self) -> Log {
        ACTIVE.store(false, Ordering::SeqCst);
        let log = state().take().expect("a recording is active").log;
        let mut disk = super::disk::Disk::new(&log);
        for (at, e) in log.events.iter().enumerate() {
            disk.step(at, e);
        }
        disk.everything().assert_equals(&self.root);
        log
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::SeqCst);
        state().take();
    }
}

impl State {
    fn add(&mut self, key: (u64, u64), name: &str) -> Node {
        let node = self.names.len();
        self.names.push(name.to_string());
        self.ids.insert(key, node);
        node
    }

    fn adopt(&mut self, path: &Path, name: &str) -> Node {
        let m = fs::symlink_metadata(path).unwrap();
        let node = self.add((m.dev(), m.ino()), name);
        let start = if m.is_dir() {
            let entries = fs::read_dir(path).unwrap().map(|e| {
                let name = e.unwrap().file_name().into_string().unwrap();
                let child = self.adopt(&path.join(&name), &name);
                (name, child)
            });
            Start::Dir(entries.collect())
        } else {
            Start::File(Arc::new(fs::read(path).unwrap()))
        };
        self.log.start.insert(node, start);
        node
    }

    fn fd(&self, fd: c_int) -> Option<Node> {
        let mut st = MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `st` is writable memory for one `stat`.
        if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: `fstat` succeeded and filled it.
        let st = unsafe { st.assume_init() };
        self.ids.get(&key(st)).copied()
    }

    /// The tracked directory that holds `path`, and the last component. `at` is the directory a
    /// relative path starts from.
    fn parent(&self, at: c_int, path: &CStr) -> Option<(Node, String)> {
        let p = path.to_str().ok()?.trim_end_matches('/');
        let (dir, name) = match p.rfind('/') {
            Some(0) => ("/", &p[1..]),
            Some(i) => p.split_at(i),
            None => (".", p),
        };
        let name = name.trim_start_matches('/').to_string();
        if dir == "." && at != libc::AT_FDCWD {
            return Some((self.fd(at)?, name));
        }
        let dir = std::ffi::CString::new(dir).ok()?;
        Some((*self.ids.get(&lookup(at, &dir)?)?, name))
    }

    /// Log the call. An error if it is to fail.
    fn call(&mut self, kind: Kind, name: &str) -> Result<(), Fault> {
        let n = self.log.calls.len();
        self.log.calls.push(Call {
            kind,
            name: name.to_string(),
        });
        match self.fault {
            Some(f) if f.at == n || self.failing == Some(kind) => {
                if f.sticky {
                    self.failing = Some(kind);
                }
                Err(f)
            }
            _ => Ok(()),
        }
    }

    fn push(&mut self, e: Event) {
        self.log.events.push(e);
    }
}

// The field types differ by platform.
#[allow(clippy::unnecessary_cast)]
fn key(st: libc::stat) -> (u64, u64) {
    (st.st_dev as u64, st.st_ino as u64)
}

fn lookup(at: c_int, path: &CStr) -> Option<(u64, u64)> {
    let mut st = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `path` is a C string and `st` writable memory for one `stat`.
    let r = unsafe {
        libc::fstatat(
            at,
            path.as_ptr(),
            st.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    // SAFETY: `fstatat` succeeded and filled it.
    (r == 0).then(|| key(unsafe { st.assume_init() }))
}

fn set_errno(e: c_int) -> c_int {
    // SAFETY: both return the address of the calling thread's `errno`.
    unsafe {
        #[cfg(target_os = "macos")]
        let p = libc::__error();
        #[cfg(not(target_os = "macos"))]
        let p = libc::__errno_location();
        *p = e;
    }
    -1
}

/// The C library's own `$name`.
macro_rules! real {
    ($name:literal as $t:ty) => {{
        static F: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
        let mut p = F.load(Ordering::Relaxed);
        if p.is_null() {
            // SAFETY: a lookup by a C string.
            p = unsafe { libc::dlsym(libc::RTLD_NEXT, $name.as_ptr()) };
            if p.is_null() {
                std::process::abort();
            }
            F.store(p, Ordering::Relaxed);
        }
        // SAFETY: `$t` is the type the C library documents for this symbol.
        unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
    }};
}

/// The state, or a return of `None` (pass the call through) while nothing is recorded or this
/// thread is already inside a hook or `Recording` operation.
macro_rules! tracked {
    () => {{
        if !ACTIVE.load(Ordering::SeqCst) {
            return None;
        }
        let _reentry = ReentryGuard::try_enter()?;
        let guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        StateGuard { guard, _reentry }
    }};
}

fn on_write(fd: c_int, buf: *const c_void, n: usize) -> Option<isize> {
    let real = real!(c"write" as unsafe extern "C" fn(c_int, *const c_void, usize) -> isize);
    let mut g = tracked!();
    let s = g.as_mut()?;
    let node = s.fd(fd)?;
    let name = s.names[node].clone();
    let (len, err) = match s.call(Kind::Write, &name) {
        Ok(()) => (n, None),
        Err(f) if f.how == How::AfterEffect => (n, Some(f.errno)),
        Err(f) if f.how == How::Short && n > 1 => (n / 2, Some(f.errno)),
        Err(f) => (0, Some(f.errno)),
    };
    let mut done = 0;
    if len > 0 {
        // SAFETY: the caller's buffer holds `n >= len` bytes.
        done = unsafe { real(fd, buf, len) };
        if done > 0 {
            // SAFETY: the position of an open descriptor.
            let end = unsafe { libc::lseek(fd, 0, libc::SEEK_CUR) };
            // SAFETY: the kernel read these `done` bytes.
            let data = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), done as usize) };
            s.push(Event::Write {
                node,
                at: end as usize - done as usize,
                data: data.into(),
            });
        }
    }
    Some(match err {
        Some(e) => set_errno(e) as isize,
        None => done,
    })
}

fn on_sync(fd: c_int) -> Option<c_int> {
    let mut g = tracked!();
    let s = g.as_mut()?;
    let node = s.fd(fd)?;
    let upto = s.log.events.len();
    let is_dir = fd_is_dir(fd);
    let kind = if is_dir {
        Kind::SyncDir
    } else {
        Kind::SyncFile
    };
    let name = s.names[node].clone();
    let result = s.call(kind, &name);
    let delay = s.sync_delay;
    if !delay.is_zero() {
        drop(g);
        std::thread::sleep(delay);
        g = state();
    }
    let s = g.as_mut()?;
    s.push(Event::Sync {
        node,
        upto,
        ok: result.is_ok(),
    });
    Some(result.map_or_else(|f| set_errno(f.errno), |()| 0))
}

fn fd_is_dir(fd: c_int) -> bool {
    let mut st = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `st` is writable memory for one `stat`, read only if `fstat` filled it.
    unsafe {
        libc::fstat(fd, st.as_mut_ptr()) == 0
            && st.assume_init().st_mode & libc::S_IFMT == libc::S_IFDIR
    }
}

fn on_truncate(fd: c_int, len: libc::off_t) -> Option<c_int> {
    let real = real!(c"ftruncate" as unsafe extern "C" fn(c_int, libc::off_t) -> c_int);
    let mut g = tracked!();
    let s = g.as_mut()?;
    let node = s.fd(fd)?;
    let name = s.names[node].clone();
    let result = s.call(Kind::Truncate, &name);
    finish(s, result, || {
        // SAFETY: the caller's arguments.
        (unsafe { real(fd, len) } == 0).then_some(Event::Truncate {
            node,
            len: len as usize,
        })
    })
}

/// Run `effect` unless the call fails without one, and log its event. `None` from `effect` is a
/// failure of the real call, which left `errno`.
fn finish(
    s: &mut State,
    result: Result<(), Fault>,
    effect: impl FnOnce() -> Option<Event>,
) -> Option<c_int> {
    match result {
        Err(f) if f.how != How::AfterEffect => return Some(set_errno(f.errno)),
        _ => {}
    }
    let Some(e) = effect() else { return Some(-1) };
    s.push(e);
    Some(result.map_or_else(|f| set_errno(f.errno), |()| 0))
}

fn on_open(path: &CStr, flags: c_int, open: impl Fn() -> c_int) -> Option<c_int> {
    if flags & (libc::O_CREAT | libc::O_TRUNC) == 0 {
        return None;
    }
    let mut g = tracked!();
    let s = g.as_mut()?;
    let (dir, name) = s.parent(libc::AT_FDCWD, path)?;
    let old = lookup(libc::AT_FDCWD, path);
    if old.is_none() && flags & libc::O_CREAT == 0 {
        return None;
    }
    if let Err(f) = s.call(Kind::Create, &name) {
        return Some(set_errno(f.errno));
    }
    let fd = open();
    if fd >= 0 {
        match old.and_then(|k| s.ids.get(&k).copied()) {
            Some(node) if flags & libc::O_TRUNC != 0 => s.push(Event::Truncate { node, len: 0 }),
            Some(_) => {}
            None => {
                let node = s.add(lookup(libc::AT_FDCWD, path)?, &name);
                s.push(Event::Create {
                    dir,
                    name,
                    node,
                    is_dir: false,
                });
            }
        }
    }
    Some(fd)
}

fn on_mkdir(path: &CStr, mode: libc::mode_t) -> Option<c_int> {
    let real = real!(c"mkdir" as unsafe extern "C" fn(*const c_char, libc::mode_t) -> c_int);
    let mut g = tracked!();
    let s = g.as_mut()?;
    let (dir, name) = s.parent(libc::AT_FDCWD, path)?;
    let result = s.call(Kind::Mkdir, &name);
    if let Err(f) = result
        && f.how != How::AfterEffect
    {
        return Some(set_errno(f.errno));
    }
    // SAFETY: the caller's arguments.
    if unsafe { real(path.as_ptr(), mode) } != 0 {
        return Some(-1);
    }
    let node = s.add(lookup(libc::AT_FDCWD, path)?, &name);
    s.push(Event::Create {
        dir,
        name,
        node,
        is_dir: true,
    });
    Some(result.map_or_else(|f| set_errno(f.errno), |()| 0))
}

fn on_rename(from: &CStr, to: &CStr) -> Option<c_int> {
    let real = real!(c"rename" as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    let mut g = tracked!();
    let s = g.as_mut()?;
    let a = s.parent(libc::AT_FDCWD, from)?;
    let b = s.parent(libc::AT_FDCWD, to)?;
    let node = *s.ids.get(&lookup(libc::AT_FDCWD, from)?)?;
    let result = s.call(Kind::Rename, &b.1);
    s.names[node].clone_from(&b.1);
    finish(s, result, || {
        // SAFETY: the caller's arguments.
        (unsafe { real(from.as_ptr(), to.as_ptr()) } == 0).then_some(Event::Rename {
            from: a,
            to: b,
            node,
        })
    })
}

fn on_unlink(at: c_int, path: &CStr, unlink: impl FnOnce() -> c_int) -> Option<c_int> {
    let mut g = tracked!();
    let s = g.as_mut()?;
    let (dir, name) = s.parent(at, path)?;
    // Removing what is not there changes nothing, whatever it returns.
    lookup(at, path)?;
    let result = s.call(Kind::Unlink, &name);
    finish(s, result, || {
        (unlink() == 0).then_some(Event::Unlink { dir, name })
    })
}

/// # Safety
/// `p` is null or points to a valid NUL-terminated C string.
unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
}

// SAFETY (all definitions below): each has the signature of the C function it replaces and
// passes the caller's arguments on unchanged.

#[unsafe(no_mangle)]
unsafe extern "C" fn write(fd: c_int, buf: *const c_void, n: usize) -> isize {
    let real = real!(c"write" as unsafe extern "C" fn(c_int, *const c_void, usize) -> isize);
    on_write(fd, buf, n).unwrap_or_else(|| unsafe { real(fd, buf, n) })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fsync(fd: c_int) -> c_int {
    let real = real!(c"fsync" as unsafe extern "C" fn(c_int) -> c_int);
    on_sync(fd).unwrap_or_else(|| unsafe { real(fd) })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fdatasync(fd: c_int) -> c_int {
    let real = real!(c"fdatasync" as unsafe extern "C" fn(c_int) -> c_int);
    on_sync(fd).unwrap_or_else(|| unsafe { real(fd) })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ftruncate(fd: c_int, len: libc::off_t) -> c_int {
    let real = real!(c"ftruncate" as unsafe extern "C" fn(c_int, libc::off_t) -> c_int);
    on_truncate(fd, len).unwrap_or_else(|| unsafe { real(fd, len) })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn mkdir(path: *const c_char, mode: libc::mode_t) -> c_int {
    let real = real!(c"mkdir" as unsafe extern "C" fn(*const c_char, libc::mode_t) -> c_int);
    unsafe { cstr(path) }
        .and_then(|name| on_mkdir(name, mode))
        .unwrap_or_else(|| unsafe { real(path, mode) })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rename(from: *const c_char, to: *const c_char) -> c_int {
    let real = real!(c"rename" as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    unsafe { cstr(from).zip(cstr(to)) }
        .and_then(|(from, to)| on_rename(from, to))
        .unwrap_or_else(|| unsafe { real(from, to) })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn unlink(path: *const c_char) -> c_int {
    let real = real!(c"unlink" as unsafe extern "C" fn(*const c_char) -> c_int);
    let real = || unsafe { real(path) };
    unsafe { cstr(path) }
        .and_then(|name| on_unlink(libc::AT_FDCWD, name, real))
        .unwrap_or_else(real)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rmdir(path: *const c_char) -> c_int {
    let real = real!(c"rmdir" as unsafe extern "C" fn(*const c_char) -> c_int);
    let real = || unsafe { real(path) };
    unsafe { cstr(path) }
        .and_then(|name| on_unlink(libc::AT_FDCWD, name, real))
        .unwrap_or_else(real)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn unlinkat(at: c_int, path: *const c_char, flags: c_int) -> c_int {
    let real = real!(c"unlinkat" as unsafe extern "C" fn(c_int, *const c_char, c_int) -> c_int);
    let real = || unsafe { real(at, path, flags) };
    unsafe { cstr(path) }
        .and_then(|name| on_unlink(at, name, real))
        .unwrap_or_else(real)
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;

    #[unsafe(no_mangle)]
    unsafe extern "C" fn ftruncate64(fd: c_int, len: libc::off64_t) -> c_int {
        unsafe { ftruncate(fd, len) }
    }

    /// `mode` is variadic in C. The 64-bit Linux ABIs pass it as they pass a third parameter.
    #[allow(invalid_runtime_symbol_definitions)]
    #[unsafe(no_mangle)]
    unsafe extern "C" fn open(path: *const c_char, flags: c_int, mode: libc::mode_t) -> c_int {
        let real = real!(c"open" as unsafe extern "C" fn(*const c_char, c_int, ...) -> c_int);
        let real = || unsafe { real(path, flags, mode) };
        unsafe { cstr(path) }
            .and_then(|name| on_open(name, flags, real))
            .unwrap_or_else(real)
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn open64(path: *const c_char, flags: c_int, mode: libc::mode_t) -> c_int {
        unsafe { open(path, flags, mode) }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::*;

    // `open` and `fcntl` are variadic, and Apple's arm64 ABI passes variadic arguments on the
    // stack: load the one they may have into the third argument register.
    #[cfg(target_arch = "aarch64")]
    std::arch::global_asm!(
        ".globl _open",
        ".p2align 2",
        "_open:",
        "ldr x2, [sp]",
        "b _prerelease_open",
        ".globl _fcntl",
        ".p2align 2",
        "_fcntl:",
        "ldr x2, [sp]",
        "b _prerelease_fcntl",
    );
    #[cfg(target_arch = "x86_64")]
    std::arch::global_asm!(
        ".globl _open",
        "_open:",
        "jmp _prerelease_open",
        ".globl _fcntl",
        "_fcntl:",
        "jmp _prerelease_fcntl",
    );

    #[unsafe(no_mangle)]
    unsafe extern "C" fn prerelease_open(path: *const c_char, flags: c_int, mode: usize) -> c_int {
        let real = real!(c"open" as unsafe extern "C" fn(*const c_char, c_int, ...) -> c_int);
        let real = || unsafe { real(path, flags, mode as c_int) };
        unsafe { cstr(path) }
            .and_then(|name| on_open(name, flags, real))
            .unwrap_or_else(real)
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn prerelease_fcntl(fd: c_int, cmd: c_int, arg: usize) -> c_int {
        let real = real!(c"fcntl" as unsafe extern "C" fn(c_int, c_int, ...) -> c_int);
        let full = cmd == libc::F_FULLFSYNC;
        let synced = if full { on_sync(fd) } else { None };
        synced.unwrap_or_else(|| unsafe { real(fd, cmd, arg) })
    }
}
