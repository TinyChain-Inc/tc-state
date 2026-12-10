//! Private fixture ownership; callers retain the root until values and streams drop.

use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug)]
pub struct TempRoot(PathBuf);

impl TempRoot {
    pub fn new() -> Arc<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();

        for attempt in 0u64.. {
            let path = std::env::temp_dir().join(format!(
                "tc-state-test-txn-{}-{stamp}-{attempt}",
                std::process::id()
            ));

            match std::fs::create_dir(&path) {
                Ok(()) => return Arc::new(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create transaction root: {error}"),
            }
        }

        unreachable!("directory-name space exhausted")
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
