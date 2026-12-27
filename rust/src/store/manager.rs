//! Multi-collection manager.

use super::VerifiedStore;
use super::options::StoreOptions;
use super::types::CollectionInfo;
use crate::disk::manifest::remove_store_files;
use crate::disk::wal::DirLock;
use crate::error::{Result, UltrafineError};
use crate::types::Metric;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::{fs, io};

type Collections = HashMap<String, Arc<VerifiedStore>>;

/// A collection name is one normal path component: not empty, `.` or `..`, and free of path
/// separators (`/` and `\`), drive prefixes and NUL.
fn validate_name(name: &str) -> Result<()> {
    let mut parts = Path::new(name).components();
    let single = matches!(
        (parts.next(), parts.next()),
        (Some(Component::Normal(part)), None) if part == std::ffi::OsStr::new(name)
    );
    if single && !name.contains(['\\', '\0']) {
        Ok(())
    } else {
        Err(UltrafineError::InvalidParameter(format!(
            "invalid collection name {name:?}: it must be one path component without \
             separators, and not empty, '.' or '..'"
        )))
    }
}

/// Remove the store directory `dir` under its lock. `.lock` goes last: once it is unlinked another
/// handle can lock the directory anew, and what is in there then is that handle's.
fn remove_store_dir(dir: &Path) -> Result<()> {
    let _lock = DirLock::acquire(dir)?;
    if dir.is_symlink() {
        // Unlinks `dir` and leaves its target alone.
        return Ok(fs::remove_dir_all(dir)?);
    }
    remove_store_files(dir)?;
    fs::remove_file(dir.join(".lock"))?;
    match fs::remove_dir(dir) {
        Err(e) if e.kind() == io::ErrorKind::DirectoryNotEmpty => Ok(()),
        removed => Ok(removed?),
    }
}

/// Multi-collection manager (`create`/`list`/`delete`/`info`/`reset`) over `VerifiedStore`.
///
/// A collection is addressed by its name: the name passed to
/// [`create_collection`](Self::create_collection), or, for a store found in `base_dir`, the name
/// of its directory. A collection lives in `base_dir/<name>`, so a name must be one path
/// component: not empty, `.` or `..`, and without `/`, `\`, a drive prefix or NUL.
pub struct StoreManager {
    base_dir: Option<PathBuf>,
    collections: RwLock<Collections>,
    /// Applied to every collection; its thread budget is one pool shared by all of them.
    options: StoreOptions,
}

impl std::fmt::Debug for StoreManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreManager")
            .field("base_dir", &self.base_dir)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl StoreManager {
    /// Open a manager over `base_dir` (`None`: in-memory collections), loading every store
    /// found in its subdirectories, each under its directory name whatever name its manifest
    /// holds. `options` applies to every collection, loaded or created later, except its `name`,
    /// `dim` and `metric`, which are ignored (each collection has its own).
    ///
    /// # Errors
    /// Those of [`StoreOptions::load`] for any collection found; `Io` if `base_dir` cannot be
    /// listed; `InvalidParameter` for a store directory whose name is not a valid collection
    /// name.
    pub fn open(base_dir: Option<PathBuf>, options: StoreOptions) -> Result<Self> {
        let options = options.without_collection_fields();
        let base_dir = base_dir.map(std::path::absolute).transpose()?;
        let mut collections = HashMap::new();
        if let Some(ref dir) = base_dir
            && dir.exists()
        {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_dir() && path.join("manifest.json").exists() {
                    let file_name = entry.file_name();
                    let name = file_name
                        .to_str()
                        .filter(|n| validate_name(n).is_ok())
                        .ok_or_else(|| {
                            UltrafineError::InvalidParameter(format!(
                                "store directory {file_name:?} is not a valid collection name"
                            ))
                        })?;
                    let store = options.clone().load(&path)?;
                    collections.insert(name.to_string(), Arc::new(store));
                }
            }
        }
        Ok(Self {
            base_dir,
            collections: RwLock::new(collections),
            options,
        })
    }

    /// The collection `name`, created (in `base_dir/name`, or in memory) if it does not exist.
    /// An existing collection is returned if `dim` (when `Some`) and `metric` equal its own.
    ///
    /// # Errors
    /// `InvalidParameter` for an invalid `name` (see the type docs) or a `metric` that differs
    /// from the existing collection's; `DimMismatch` for a different `dim`; otherwise those of
    /// [`StoreOptions::open_or_create`] or [`StoreOptions::in_memory`].
    pub fn create_collection(
        &self,
        name: &str,
        dim: Option<usize>,
        metric: Metric,
    ) -> Result<Arc<VerifiedStore>> {
        validate_name(name)?;
        let mut guard = self.write();
        let opts = self.options.clone().name(name).dim(dim).metric(metric);
        if let Some(existing) = guard.get(name) {
            opts.check_existing(existing)?;
            return Ok(Arc::clone(existing));
        }
        let store = Arc::new(match self.base_dir {
            Some(ref base) => opts.open_or_create(base.join(name))?,
            None => opts.in_memory()?,
        });
        guard.insert(name.to_string(), Arc::clone(&store));
        Ok(store)
    }

    /// The open collection `name`.
    ///
    /// # Errors
    /// `CollectionError` when no collection has that name.
    pub fn get_collection(&self, name: &str) -> Result<Arc<VerifiedStore>> {
        self.read().get(name).cloned().ok_or_else(|| {
            UltrafineError::CollectionError(format!("collection '{name}' not found"))
        })
    }

    /// Collection names, sorted.
    #[must_use]
    pub fn list_collections(&self) -> Vec<String> {
        let mut names: Vec<String> = self.read().keys().cloned().collect();
        names.sort();
        names
    }

    /// Close collection `name` and remove its directory under `base_dir`.
    ///
    /// # Errors
    /// `CollectionError` when no collection has that name; [`VerifiedStore::close`] errors;
    /// `StoreLocked`, with nothing removed, when another handle opened the directory after the
    /// close;
    /// `Io` when the directory cannot be removed. The collection leaves the manager in every
    /// case but the first.
    ///
    /// After a crash or an `Io` error the directory holds no store: [`Self::open`] skips it, and
    /// [`Self::create_collection`] of the same name removes what is left.
    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let mut guard = self.write();
        let Some(store) = guard.remove(name) else {
            return Err(UltrafineError::CollectionError(format!(
                "collection '{name}' not found"
            )));
        };
        store.close()?;
        drop(store);
        if let Some(ref base) = self.base_dir {
            let col_dir = base.join(name);
            if col_dir.exists() {
                remove_store_dir(&col_dir)?;
            }
        }
        Ok(())
    }

    /// [`VerifiedStore::info`] of collection `name`, with `name` set to the collection's name
    /// here (a store loaded from `base_dir` may hold another name in its manifest).
    ///
    /// # Errors
    /// `CollectionError` when no collection has that name.
    pub fn collection_info(&self, name: &str) -> Result<CollectionInfo> {
        let mut info = self.get_collection(name)?.info();
        info.name = name.to_string();
        Ok(info)
    }

    /// Delete collection `name` and create an empty one with the same `dim` and `metric`.
    ///
    /// # Errors
    /// Those of [`Self::delete_collection`] and [`Self::create_collection`].
    pub fn reset_collection(&self, name: &str) -> Result<Arc<VerifiedStore>> {
        let old = self.get_collection(name)?;
        let info = old.info();
        drop(old);
        self.delete_collection(name)?;
        self.create_collection(name, info.dim, info.metric)
    }

    // The map is only changed by single `insert` / `remove` calls, so a panic elsewhere under
    // the lock (store open, close) leaves it consistent.
    fn read(&self) -> RwLockReadGuard<'_, Collections> {
        self.collections
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, Collections> {
        self.collections
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }
}
