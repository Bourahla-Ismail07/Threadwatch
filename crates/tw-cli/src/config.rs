//! Project folder and `tw.toml`.
use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    pub python: Option<String>,
    pub make: Option<String>,
    pub mpiexec: Option<String>,
    /// MSYS2 folder (Windows): `make` and `gcc` are run through its UCRT64 shell.
    pub msys2_root: Option<String>,
    pub data_root: String,
    pub runs_root: String,
    pub results: String,
    pub window: u32,
    pub stride: u32,
    pub port: u16,
    /// Size cap (samples) above which PY-SEQ and Isolation Forest ask for confirmation.
    pub slow_cap: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            python: None,
            make: None,
            mpiexec: None,
            msys2_root: None,
            data_root: "data/series".into(),
            runs_root: "runs".into(),
            results: "experiments/out/results.csv".into(),
            window: 256,
            stride: 1,
            port: 8000,
            slow_cap: 2_000_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Project {
    pub root: PathBuf,
    pub cfg: Config,
}

pub fn parse_config(text: &str) -> Result<Config, String> {
    toml::from_str(text).map_err(|e| format!("tw.toml: {e}"))
}

fn looks_like_root(p: &Path) -> bool {
    p.join("tw.toml").is_file() || (p.join("pyproject.toml").is_file() && p.join("Makefile").is_file())
}

pub fn find_root(start: &Path) -> Option<PathBuf> {
    start.ancestors().find(|p| looks_like_root(p)).map(Path::to_path_buf)
}

impl Project {
    pub fn discover() -> Result<Project, String> {
        let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        let root = find_root(&cwd).ok_or_else(|| {
            "not inside a Threadwatch project (no tw.toml, or pyproject.toml + Makefile, in this or a parent folder)".to_string()
        })?;
        let cfg = match std::fs::read_to_string(root.join("tw.toml")) {
            Ok(t) => parse_config(&t)?,
            Err(_) => Config::default(),
        };
        Ok(Project { root, cfg })
    }

    pub fn path(&self, rel: &str) -> PathBuf {
        let p = Path::new(rel);
        if p.is_absolute() { p.to_path_buf() } else { self.root.join(p) }
    }

    pub fn data_root(&self) -> PathBuf {
        self.path(&self.cfg.data_root)
    }
    pub fn runs_root(&self) -> PathBuf {
        self.path(&self.cfg.runs_root)
    }
    pub fn results_csv(&self) -> PathBuf {
        self.path(&self.cfg.results)
    }

    /// python: tw.toml, then the project's .venv, then PATH.
    pub fn python(&self) -> Option<PathBuf> {
        if let Some(p) = &self.cfg.python {
            return Some(PathBuf::from(p));
        }
        for rel in [".venv/Scripts/python.exe", ".venv/bin/python"] {
            let p = self.root.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
        which::which("python").or_else(|_| which::which("python3")).ok()
    }

    pub fn mpiexec(&self) -> Option<PathBuf> {
        if let Some(p) = &self.cfg.mpiexec {
            return Some(PathBuf::from(p));
        }
        which::which("mpiexec").ok()
    }

    /// MSYS2 root on Windows (tw.toml, else C:\msys64 when it exists).
    pub fn msys2(&self) -> Option<PathBuf> {
        if !cfg!(windows) {
            return None;
        }
        let p = PathBuf::from(self.cfg.msys2_root.clone().unwrap_or_else(|| r"C:\msys64".into()));
        p.join("usr").join("bin").join("bash.exe").is_file().then_some(p)
    }
}
