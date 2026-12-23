use std::path::Path;

use serde_json::Value;

use crate::ui::thousands;

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetInfo {
    pub name: String,
    pub n: u64,
    pub source: String,
    pub labelled: bool,
}

impl DatasetInfo {
    pub fn describe(&self) -> String {
        format!("{} samples · {} · {}", thousands(self.n), self.source, if self.labelled { "labelled" } else { "no labels" })
    }
}

/// Rows of the dataset menu shown at once; the rest scrolls.
const MENU_ROWS: usize = 10;

/// The dataset menu of `tw run` and `tw race`. The list is longer than a terminal window, and a menu taller than
/// the window is printed again at every key press, so only a few rows are shown and typing narrows the list.
pub fn pick(series: &[DatasetInfo], last: Option<String>) -> std::io::Result<String> {
    let mut s = cliclack::select("Dataset (type to filter, arrows to move)").max_rows(MENU_ROWS).filter_mode();
    for d in series {
        s = s.item(d.name.clone(), d.name.clone(), d.describe());
    }
    if let Some(l) = last {
        s = s.initial_value(l);
    }
    s.interact()
}

/// Series found in `data/series/*.json`, read by the CLI itself (no Python call). An entry whose `.f32` file is
/// missing or whose size disagrees with `n` (4 bytes per sample) is hidden; so is one whose labels file has the
/// wrong length.
pub fn list(root: &Path) -> Vec<DatasetInfo> {
    let Ok(rd) = std::fs::read_dir(root) else { return vec![] };
    let mut out = vec![];
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&p) else { continue };
        let Ok(v) = serde_json::from_slice::<Value>(&bytes) else { continue };
        let (Some(name), Some(n)) = (v["name"].as_str(), v["n"].as_u64()) else { continue };
        if p.file_stem().and_then(|s| s.to_str()) != Some(name) {
            continue;
        }
        match std::fs::metadata(root.join(format!("{name}.f32"))) {
            Ok(m) if m.len() == 4 * n => {}
            _ => continue,
        }
        let labels = std::fs::metadata(root.join(format!("{name}.labels.u8")));
        let labelled = match labels {
            Ok(m) if m.len() == n => true,
            Ok(_) => continue,
            Err(_) => false,
        };
        out.push(DatasetInfo { name: name.to_string(), n, source: v["source"].as_str().unwrap_or("?").to_string(), labelled });
    }
    out.sort_by(|a, b| (a.source != "synthetic", a.n, &a.name).cmp(&(b.source != "synthetic", b.n, &b.name)));
    out
}
