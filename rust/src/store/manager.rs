//! Multi-collection manager.

use super::VerifiedStore;
use super::options::StoreOptions;
use super::types::CollectionInfo;
use crate::error::{Result, UltrafineError};
use crate::types::Metric;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::RwLock;

/// Multi-collection manager (`create`/`list`/`delete`/`info`/`reset`) over `VerifiedStore`.
pub struct StoreManager {
    base_dir: Option<PathBuf>,
    collections: RwLock<HashMap<String, Arc<VerifiedStore>>>,
    /// Applied to every collection; its thread budget is one pool shared by all of them.
    options: StoreOptions,
}

impl StoreManager {
    /// Open a manager over `base_dir` (`None`: in-memory collections), loading every store
    /// found in its subdirectories. `options` supplies `mmap`, `durability`, `config` and
    /// `threads` for every collection, loaded or created later; its `name`, `dim` and `metric`
    /// are ignored (each collection has its own).
    ///
    /// # Errors
    /// Those of [`StoreOptions::load`] for any collection found; `Io` if `base_dir` cannot be
    /// listed.
    pub fn open(base_dir: Option<PathBuf>, options: StoreOptions) -> Result<Self> {
        let options = options.without_collection_fields();
        let mut collections = HashMap::new();
        if let Some(ref dir) = base_dir
            && dir.exists()
        {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_dir() && path.join("manifest.json").exists() {
                    let store = options.clone().load(&path)?;
                    let name = store.info().name;
                    collections.insert(name, Arc::new(store));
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
    /// An existing collection is returned as is, whatever `dim` and `metric` say.
    ///
    /// # Errors
    /// Those of [`StoreOptions::open_or_create`] or [`StoreOptions::in_memory`].
    pub fn create_collection(
        &self,
        name: &str,
        dim: Option<usize>,
        metric: Metric,
    ) -> Result<Arc<VerifiedStore>> {
        let mut guard = self.collections.write().expect("manager lock poisoned");
        if let Some(existing) = guard.get(name) {
            return Ok(Arc::clone(existing));
        }
        let opts = self.options.clone().name(name).dim(dim).metric(metric);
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
        self.collections
            .read()
            .expect("manager lock poisoned")
            .get(name)
            .cloned()
            .ok_or_else(|| {
                UltrafineError::CollectionError(format!("collection '{name}' not found"))
            })
    }

    /// Collection names, sorted.
    #[must_use]
    pub fn list_collections(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .collections
            .read()
            .expect("manager lock poisoned")
            .keys()
            .cloned()
            .collect();
        names.sort();
        names
    }

    /// Close collection `name` and remove its directory under `base_dir`.
    ///
    /// # Errors
    /// `CollectionError` when no collection has that name; [`VerifiedStore::close`] errors;
    /// `Io` when the directory cannot be removed. The collection leaves the manager in every
    /// case but the first.
    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let mut guard = self.collections.write().expect("manager lock poisoned");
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
                fs::remove_dir_all(col_dir)?;
            }
        }
        Ok(())
    }

    /// [`VerifiedStore::info`] of collection `name`.
    ///
    /// # Errors
    /// `CollectionError` when no collection has that name.
    pub fn collection_info(&self, name: &str) -> Result<CollectionInfo> {
        Ok(self.get_collection(name)?.info())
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
}
