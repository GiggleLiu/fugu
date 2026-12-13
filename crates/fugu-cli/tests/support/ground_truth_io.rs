use serde_json::Value;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

pub struct GroundTruthCache(pub PathBuf);

impl GroundTruthCache {
    pub fn create() -> io::Result<Self> {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("ground-truth-cache");
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    pub fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_fugu"));
        command.arg("--json").env("FUGU_CACHE_DIR", &self.0);
        command
    }
}

fn fingerprint(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

impl GroundTruthCache {
    pub fn for_binary(root: &Path, binary: &[u8]) -> Self {
        GroundTruthCache(root.join(format!("score-v1/{:016x}", fingerprint(binary))))
    }

    fn command_path(&self, args: &[String]) -> PathBuf {
        self.0.join(format!("cmd-{:016x}.bin", fingerprint(args)))
    }

    // The checksum covers both the exact argument vector and the original stdout.
    pub fn read(&self, args: &[String]) -> Option<Value> {
        let bytes = fs::read(self.command_path(args)).ok()?;
        let (header, json) = bytes.split_at_checked(8)?;
        if header != fingerprint((args, json)).to_le_bytes() {
            return None;
        }
        serde_json::from_slice(json).ok()
    }

    pub fn save(&self, args: &[String], json: &[u8]) -> io::Result<()> {
        use std::io::Write;
        let path = self.command_path(args);
        fs::create_dir_all(&self.0)?;
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut file = fs::File::create(&tmp)?;
        file.write_all(&fingerprint((args, json)).to_le_bytes())?;
        file.write_all(json)?;
        drop(file);
        fs::rename(tmp, path)
    }
}
