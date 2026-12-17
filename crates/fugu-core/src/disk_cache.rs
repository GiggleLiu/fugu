//! Shared primitives for versioned JSON caches.

use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    fs,
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use serde::{de::DeserializeOwned, Serialize};

pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325_u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_atomic(path: &Path, dir: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);
    fs::create_dir_all(dir)?;
    let temp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
    let written = file.write_all(bytes);
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

/// Hash `key` as JSON with FNV-1a and build `{dir}/{prefix}_{hash:016x}.json`.
#[cfg(not(target_arch = "wasm32"))]
pub fn json_cache_path(
    dir: &Path,
    prefix: &str,
    key: &impl Serialize,
) -> serde_json::Result<PathBuf> {
    let inputs = serde_json::to_vec(key)?;
    let hash = fnv1a(&inputs);
    Ok(dir.join(format!("{prefix}_{hash:016x}.json")))
}

/// Read and deserialize a JSON cache entry from `path`, returning `Some(value)` iff valid and
/// accepted by `validate`.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_json<V: DeserializeOwned>(path: &Path, validate: impl FnOnce(&V) -> bool) -> Option<V> {
    let bytes = fs::read(path).ok()?;
    let value = serde_json::from_slice::<V>(&bytes).ok()?;
    validate(&value).then_some(value)
}

/// Atomically write `value` as JSON to `path`. When `round_trip` is true, returns the
/// deserialized bytes so cache misses and hits share identical floating-point values.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_json<V: Serialize + DeserializeOwned>(
    path: &Path,
    dir: &Path,
    value: V,
    round_trip: bool,
) -> V {
    if let Ok(bytes) = serde_json::to_vec(&value) {
        if round_trip {
            if let Ok(cached) = serde_json::from_slice(&bytes) {
                let _ = write_atomic(path, dir, &bytes);
                return cached;
            }
            return value;
        }
        let _ = write_atomic(path, dir, &bytes);
    }
    value
}

/// Load a validated JSON cache entry at `{cache_dir}/{prefix}_{fnv1a(key):016x}.json`, or compute
/// and atomically store it on a miss. Runs `compute` directly on `wasm32` or when `cache_dir` is
/// `None`.
pub fn load_or_compute_json<K, V, E>(
    cache_dir: Option<&Path>,
    prefix: &str,
    key: &K,
    round_trip: bool,
    validate: impl FnOnce(&V) -> bool,
    compute: impl FnOnce() -> Result<V, E>,
) -> Result<V, E>
where
    K: Serialize,
    V: Serialize + DeserializeOwned,
{
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(dir) = cache_dir {
        if let Ok(path) = json_cache_path(dir, prefix, key) {
            if let Some(cached) = read_json(&path, validate) {
                return Ok(cached);
            }
            let value = compute()?;
            return Ok(write_json(&path, dir, value, round_trip));
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (cache_dir, prefix, key, round_trip, validate);
    compute()
}
