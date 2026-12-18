//! Multi-collection manager.

use crate::error::{Result, UltrafineError};
use crate::threads::ThreadBudget;
use std::fs;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use super::VerifiedStore;
use super::types::CollectionInfo;
use crate::types::Metric;
use std::sync::RwLock;

/// Multi-collection manager (`create`/`list`/`delete`/`info`/`reset`) over `VerifiedStore`.
pub struct StoreManager {
    base_dir: Option<PathBuf>,
    collections: RwLock<HashMap<String, Arc<VerifiedStore>>>,
    /// Shared by every collection: one pool for the manager, not one per collection.
    threads: ThreadBudget,
}

impl StoreManager {
    /// Open a manager (loading existing persisted collections under `base_dir` if present).
    pub fn open(base_dir: Option<PathBuf>, use_mmap: bool, auto_persist: bool) -> Result<Self> {
        Self::open_with_threads(base_dir, use_mmap, auto_persist, ThreadBudget::Global)
    }

    /// [`Self::open`] with every collection, loaded or created later, scanning on `threads`.
    pub fn open_with_threads(
        base_dir: Option<PathBuf>,
        use_mmap: bool,
        auto_persist: bool,
        threads: ThreadBudget,
    ) -> Result<Self> {
        let mut collections = HashMap::new();
        if let Some(ref dir) = base_dir
            && dir.exists()
        {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_dir() && path.join("manifest.json").exists() {
                    let store = VerifiedStore::load(&path, use_mmap, auto_persist)?
                        .with_threads(threads.clone());
                    let name = store.info().name;
                    collections.insert(name, Arc::new(store));
                }
            }
        }
        Ok(Self {
            base_dir,
            collections: RwLock::new(collections),
            threads,
        })
    }

    pub fn create_collection(
        &self,
        name: &str,
        dim: Option<usize>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
    ) -> Result<Arc<VerifiedStore>> {
        let mut guard = self.collections.write().expect("manager lock poisoned");
        if let Some(existing) = guard.get(name) {
            return Ok(Arc::clone(existing));
        }
        let col_dir = self.base_dir.as_ref().map(|b| b.join(name));
        let store = Arc::new(
            match col_dir {
                Some(ref d) => {
                    VerifiedStore::open_or_create(name, d, dim, metric, auto_persist, use_mmap)?
                }
                None => VerifiedStore::new(name, dim, metric, None, auto_persist, use_mmap)?,
            }
            .with_threads(self.threads.clone()),
        );
        guard.insert(name.to_string(), Arc::clone(&store));
        Ok(store)
    }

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

    pub fn collection_info(&self, name: &str) -> Result<CollectionInfo> {
        Ok(self.get_collection(name)?.info())
    }

    pub fn reset_collection(&self, name: &str) -> Result<Arc<VerifiedStore>> {
        let old = self.get_collection(name)?;
        let info = old.info();
        let (auto_persist, use_mmap) = {
            let guard = old.read_inner();
            (guard.auto_persist, guard.use_mmap)
        };
        drop(old);
        self.delete_collection(name)?;
        self.create_collection(name, info.dim, info.metric, auto_persist, use_mmap)
    }
}
