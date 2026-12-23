//! `tw results`: summary tables from results.csv (medians per cell, speed-up against the C-1 median).
use std::collections::BTreeMap;

use serde_json::json;

use crate::cli::ResultsArgs;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::ui::{fmt_seconds, thousands, Ui};

#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    pub dataset: String,
    pub n: u64,
    pub detector: String,
    pub label: String,
    pub order: u32,
    pub cores: u32,
    pub median_s: f64,
    pub runs: usize,
    pub identical: Option<bool>,
}

pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = v.len() / 2;
    if v.len() % 2 == 1 { v[m] } else { (v[m - 1] + v[m]) / 2.0 }
}

/// Read the CSV text; rows with a status other than ok, and warm-up rows (repeat 0), are left out.
pub fn summarise(text: &str, detector: Option<&str>, dataset: Option<&str>) -> Result<Vec<Cell>, String> {
    let mut rd = csv::Reader::from_reader(text.as_bytes());
    let headers = rd.headers().map_err(|e| e.to_string())?.clone();
    let col = |n: &str| headers.iter().position(|h| h == n).ok_or_else(|| format!("results.csv has no column '{n}'"));
    let (cd, cn, cdet, cm, cq, cp, ct) = (col("dataset")?, col("n")?, col("detector")?, col("mode")?, col("q_ranks")?, col("p_threads")?, col("total_s")?);
    let (cs, cr, ci) = (headers.iter().position(|h| h == "status"), headers.iter().position(|h| h == "repeat"), headers.iter().position(|h| h == "identical"));
    type Key = (String, u64, String, String, u32, u32);
    let mut groups: BTreeMap<Key, (Vec<f64>, Vec<bool>)> = BTreeMap::new();
    for rec in rd.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        if cs.is_some_and(|i| !matches!(rec.get(i).unwrap_or("ok"), "" | "ok")) { continue; }
        if cr.is_some_and(|i| rec.get(i) == Some("0")) { continue; }
        let (ds, det) = (rec[cd].to_string(), rec[cdet].to_string());
        if detector.is_some_and(|d| d != det) || dataset.is_some_and(|d| d != ds) { continue; }
        let Ok(t) = rec[ct].parse::<f64>() else { continue };
        let key = (ds, rec[cn].parse().unwrap_or(0), det, rec[cm].to_string(), rec[cq].parse().unwrap_or(1), rec[cp].parse().unwrap_or(1));
        let e = groups.entry(key).or_default();
        e.0.push(t);
        if let Some(i) = ci && let Some(b) = rec.get(i) && !b.is_empty() { e.1.push(b.eq_ignore_ascii_case("true")); }
    }
    let mut cells: Vec<Cell> = groups.into_iter().map(|((dataset, n, detector, mode, q, p), (mut ts, ids))| {
        let (label, order) = match mode.as_str() {
            "PY-SEQ" => ("PY-SEQ".to_string(), 0),
            "C-1" => ("C-1".to_string(), 1),
            "OMP" => (format!("OMP-{p}"), 2),
            "MPI" => (format!("MPI-{q}"), 3),
            "HYB" => (format!("HYB-{q}×{p}"), 4),
            other => (other.to_string(), 5),
        };
        Cell { dataset, n, detector, label, order, cores: q * p, runs: ts.len(), median_s: median(&mut ts), identical: if ids.is_empty() { None } else { Some(ids.iter().all(|b| *b)) } }
    }).collect();
    cells.sort_by(|a, b| (&a.detector, a.n, &a.dataset, a.order, a.cores).cmp(&(&b.detector, b.n, &b.dataset, b.order, b.cores)));
    Ok(cells)
}

pub fn run(ui: &Ui, project: &Project, a: &ResultsArgs) -> TwResult<()> {
    let path = project.results_csv();
    let text = std::fs::read_to_string(&path).map_err(|_| TwError::Failed(format!("no results yet: {} not found (run `tw bench`, D-08)", project.cfg.results)))?;
    let cells = summarise(&text, a.detector.as_deref(), a.dataset.as_deref()).map_err(TwError::Failed)?;
    if cells.is_empty() {
        return Err(TwError::Failed("no matching rows in results.csv".into()));
    }
    let t1 = |c: &Cell| cells.iter().find(|x| x.label == "C-1" && x.dataset == c.dataset && x.detector == c.detector && x.n == c.n).map(|x| x.median_s);
    if ui.json {
        let arr: Vec<_> = cells.iter().map(|c| {
            let sp = t1(c).map(|t| t / c.median_s);
            json!({"dataset": c.dataset, "n": c.n, "detector": c.detector, "mode": c.label, "medianSeconds": c.median_s, "runs": c.runs,
                   "speedup": sp, "efficiency": sp.map(|s| s / f64::from(c.cores.max(1))), "identical": c.identical})
        }).collect();
        println!("{}", serde_json::Value::Array(arr));
        return Ok(());
    }
    let mut last = (String::new(), String::new(), 0u64);
    for c in &cells {
        let key = (c.detector.clone(), c.dataset.clone(), c.n);
        if key != last {
            println!("\n{}", ui.bold(&format!("{} · {} ({} samples)", c.detector, c.dataset, thousands(c.n))));
            println!("{:<10} {:>10} {:>9} {:>11} {:>10} {:>5}", "mode", "median", "speed-up", "efficiency", "identical", "runs");
            last = key;
        }
        let sp = t1(c).map(|t| t / c.median_s);
        let id = match c.identical { Some(true) => ui.tick(), Some(false) => ui.cross(), None => "-".into() };
        println!("{:<10} {:>10} {:>9} {:>11} {:>10} {:>5}", c.label, fmt_seconds(c.median_s * 1000.0),
            sp.map(|s| format!("{s:.1}x")).unwrap_or_else(|| "-".into()),
            sp.map(|s| format!("{:.0}%", 100.0 * s / f64::from(c.cores.max(1)))).unwrap_or_else(|| "-".into()), id, c.runs);
    }
    Ok(())
}
