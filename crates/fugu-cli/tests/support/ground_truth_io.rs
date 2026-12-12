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
