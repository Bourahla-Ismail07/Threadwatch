//! Last choices, offered as defaults on the next run: `~/.config/tw/last.json` (`%APPDATA%\tw\last.json` on Windows).
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Last {
    pub dataset: Option<String>,
    pub detector: Option<String>,
    pub mode: Option<String>,
    pub threads: Option<u32>,
    pub ranks: Option<u32>,
    pub input: Option<String>,
    pub window: Option<u32>,
    pub stride: Option<u32>,
}

pub fn path() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("TW_CONFIG_DIR") {
        return Some(PathBuf::from(d).join("last.json"));
    }
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    }?;
    Some(base.join("tw").join("last.json"))
}

pub fn load() -> Last {
    path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn save(l: &Last) {
    if let Some(p) = path() {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(p, serde_json::to_vec_pretty(l).unwrap_or_default());
    }
}
