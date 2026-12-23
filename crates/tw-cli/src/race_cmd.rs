//! `tw race`: modes one after another on the same data, one bar per mode, then a speed-up table.
//! Modes never run at the same time: they would compete for the same cores.
use indicatif::MultiProgress;
use serde_json::Value;

use crate::cli::RaceArgs;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::modes::{parse_list, Kind, Mode};
use crate::prompts::cancelled;
use crate::prompts::datasets;
use crate::prompts::last::{self, Last};
use crate::prompts::params::{self, Check};
use crate::run_cmd::{execute, RaceRef, RunParams};
use crate::ui::lanes::{BarViewer, PlainViewer, Viewer};
use crate::ui::{boxed, fmt_seconds, gbar_segs, pad_end, pad_start, plain_seg, seg, spinner, Seg, Ui, ACCENT, ALERT, MUTED};

fn pick_modes(ui: &Ui, a: &RaceArgs, logical: u32) -> TwResult<Vec<Mode>> {
    if let Some(list) = &a.modes {
        let modes = parse_list(list).map_err(TwError::Usage)?;
        if modes.is_empty() { return Err(TwError::Usage("--modes is empty".into())); }
        return Ok(modes);
    }
    if !ui.interactive {
        return Err(TwError::Usage("missing: --modes".into()));
    }
    let all = [Mode::c1(), Mode::omp(2), Mode::omp(4), Mode::omp(8), Mode::mpi(2), Mode::mpi(4), Mode::hyb(2, 2), Mode::hyb(2, 4)];
    let mut ms = cliclack::multiselect("Modes (Space ticks, Enter confirms)").required(true);
    for m in all.iter().filter(|m| m.cores() <= logical) {
        ms = ms.item(*m, m.label(), "");
    }
    ms = ms.initial_values(vec![Mode::c1(), Mode::omp(2), Mode::omp(4)].into_iter().filter(|m| m.cores() <= logical).collect());
    cancelled(ms.interact())
}

pub fn run(ui: &Ui, project: &Project, a: &RaceArgs) -> TwResult<()> {
    let logical = num_cpus::get() as u32;
    let series = datasets::list(&project.data_root());
    let missing: Vec<&str> = [("--dataset", a.dataset.is_none()), ("--detector", a.detector.is_none()), ("--modes", a.modes.is_none())]
        .iter().filter(|(_, m)| *m).map(|(n, _)| *n).collect();
    if !missing.is_empty() && !ui.interactive {
        return Err(TwError::Usage(format!("missing: {}", missing.join(", "))));
    }
    let lastc = last::load();
    if !missing.is_empty() { cancelled(cliclack::intro("tw race"))?; }
    let dataset = match &a.dataset {
        Some(d) => d.clone(),
        None => {
            if series.is_empty() { return Err(TwError::Failed("no usable series found".into())); }
            cancelled(datasets::pick(&series, lastc.dataset.clone()))?
        }
    };
    let detector = match &a.detector {
        Some(d) => d.clone(),
        None => {
            let mut s = cliclack::select("Detector");
            for (k, l, h) in params::DETECTORS { s = s.item(k.to_string(), l, h); }
            if let Some(l) = lastc.detector.clone() { s = s.initial_value(l); }
            cancelled(s.interact())?
        }
    };
    let modes = pick_modes(ui, a, logical)?;
    for m in &modes {
        params::check_combo(&detector, m.kind).map_err(TwError::Usage)?;
        if m.cores() > logical && !a.allow_oversubscribe
            && let Check::Confirm(q) = params::check_ranks(m.ranks, m.threads, logical) {
                return Err(TwError::Usage(format!("{} {q} Pass --allow-oversubscribe to run anyway.", m)));
            }
    }
    // C-1 first: it is the reference for speed-up, efficiency and the identical check
    let mut order = vec![Mode::c1()];
    order.extend(modes.iter().copied().filter(|m| m.kind != Kind::C1));
    let (window, stride) = (a.window.unwrap_or(project.cfg.window), a.stride.unwrap_or(project.cfg.stride));
    last::save(&Last { dataset: Some(dataset.clone()), detector: Some(detector.clone()), window: Some(window), stride: Some(stride), ..lastc });

    let tmp = std::env::temp_dir().join(format!("tw-race-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(TwError::from)?;
    let ref_path = tmp.join("ref.npy");

    let multi = if ui.anim { MultiProgress::new() } else { MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::hidden()) };
    let bars: Vec<_> = order.iter().map(|m| spinner::bar_in(&multi, 100, &format!("{} {}", m.marker(ui.utf8), m))).collect();

    let mut results: Vec<(Mode, Result<Value, String>)> = vec![];
    let mut t1: Option<f64> = None;
    let mut cancelled_run = false;
    for (i, m) in order.iter().enumerate() {
        let p = RunParams { dataset: dataset.clone(), detector: detector.clone(), mode: *m, input: "file".into(), window, stride, no_ref: true, oversub: a.allow_oversubscribe };
        let reference = t1.map(|t| RaceRef { ref_scores: &ref_path, t1_ms: t });
        bars[i].reset_elapsed();                       // the clock of a bar starts with its own mode, not with the race
        let mut bar_view = BarViewer { bar: bars[i].clone() };
        let mut plain = PlainViewer::new(ui, &m.label());
        let viewer: &mut dyn Viewer = if ui.anim { &mut bar_view } else { &mut plain };
        let save = (m.kind == Kind::C1).then_some(ref_path.as_path());
        match execute(ui, project, &p, save, reference.as_ref(), Some(viewer)) {
            Ok(v) => {
                if m.kind == Kind::C1 { t1 = v["elapsedMs"].as_f64(); }
                bars[i].set_length(100);                       // a finished mode always shows 100%
                bars[i].set_position(100);
                bars[i].finish_with_message(format!("{} {} {}", m.marker(ui.utf8), m, fmt_seconds(v["elapsedMs"].as_f64().unwrap_or(0.0))));
                if !ui.anim && !ui.json && !ui.quiet { println!("{}", crate::ui::summary_line(ui, &v)); }
                results.push((*m, Ok(v)));
            }
            Err(TwError::Cancelled) => { cancelled_run = true; break; }
            Err(e) => {
                bars[i].abandon_with_message(format!("{} {} failed", m.marker(ui.utf8), m));
                results.push((*m, Err(e.to_string())));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    if cancelled_run { return Err(TwError::Cancelled); }

    if ui.json {
        let arr: Vec<Value> = results.iter().map(|(m, r)| match r { Ok(v) => v.clone(), Err(e) => serde_json::json!({"status": "error", "mode": m.label(), "message": e}) }).collect();
        println!("{}", Value::Array(arr));
    } else if ui.utf8 {
        print_box(ui, &dataset, &detector, &results);
    } else {
        print_plain(ui, &results);
    }
    if results.iter().any(|(_, r)| r.is_err()) { Err(TwError::Failed("some modes failed".into())) } else { Ok(()) }
}

fn id_mark(ui: &Ui, v: &Value) -> Seg {
    match v["identical"].as_bool() {
        Some(true) => seg(if ui.utf8 { "✔" } else { "ok" }, Some(crate::ui::OK)),      // plain glyph + colour: escape codes must not be measured as width
        Some(false) => seg(if ui.utf8 { "✗" } else { "no" }, Some(ALERT)),
        None => seg("-", Some(MUTED)),
    }
}

/// The result table in a rounded box: mode, time, speed-up, a relative-speed bar, efficiency, identical, F1.
fn print_box(ui: &Ui, dataset: &str, detector: &str, results: &[(Mode, Result<Value, String>)]) {
    let best = results.iter().filter_map(|(_, r)| r.as_ref().ok()).filter_map(|v| v["speedup"].as_f64()).fold(1.0_f64, f64::max);
    let head = seg(format!("  {}{}{}  {}{}   {}", pad_end("Mode", 9), pad_start("Time", 8), pad_start("Speed-up", 9), pad_end("Relative speed", 18), pad_start("Eff.", 5), pad_start("F1", 4)), Some(MUTED));
    let mut rows: Vec<Vec<Seg>> = vec![vec![head]];
    for (m, r) in results {
        let mut row = vec![seg(format!("{} ", m.marker(true)), Some(m.colour())), plain_seg(pad_end(&m.to_string(), 9))];
        match r {
            Ok(v) => {
                let sp = v["speedup"].as_f64();
                row.push(plain_seg(pad_start(&fmt_seconds(v["elapsedMs"].as_f64().unwrap_or(0.0)), 8)));
                row.push(plain_seg(pad_start(&sp.map(|x| format!("{x:.1}x")).unwrap_or_else(|| "1.0x".into()), 9)));
                row.push(plain_seg("  "));
                row.extend(gbar_segs(ui, sp.unwrap_or(1.0) / best, 18, None));
                row.push(plain_seg(pad_start(&v["efficiency"].as_f64().map(|x| format!("{x:.0}%")).unwrap_or_else(|| "-".into()), 5)));
                row.push(plain_seg(" "));
                row.push(id_mark(ui, v));
                row.push(seg(pad_start(&v["f1"].as_f64().map(|x| format!("{x:.2}")).unwrap_or_else(|| "-".into()), 6), Some(MUTED)));
            }
            Err(e) => row.push(seg(e.clone(), Some(ALERT))),
        }
        rows.push(row);
    }
    rows.push(vec![]);
    rows.push(vec![seg("speed-up and efficiency are against C-1 (T1)", Some(MUTED))]);
    println!();
    for line in boxed(ui, &format!("Race {} {dataset} {} {detector} {} one after another", ui.dot(), ui.dot(), ui.dot()), rows, 72, Some(ACCENT)) {
        println!("{}", ui.render_row(&line));
    }
}

/// ASCII / no-UTF-8 table. Text is padded before it is coloured, so the columns line up.
fn print_plain(ui: &Ui, results: &[(Mode, Result<Value, String>)]) {
    println!("\n{:<14} {:>10} {:>9} {:>11} {:>10} {:>6}", "mode", "time", "speed-up", "efficiency", "identical", "F1");
    for (m, r) in results {
        let name = ui.paint(m.colour(), &pad_end(&format!("{} {}", m.marker(ui.utf8), m), 14));
        match r {
            Ok(v) => {
                let sp = v["speedup"].as_f64().map(|x| format!("{x:.1}x")).unwrap_or_else(|| "-".into());
                let ef = v["efficiency"].as_f64().map(|x| format!("{x:.0}%")).unwrap_or_else(|| "-".into());
                let id = match v["identical"].as_bool() {
                    Some(true) => ui.paint(crate::ui::OK, &pad_start("ok", 10)),
                    Some(false) => ui.paint(ALERT, &pad_start("DIFFERENT", 10)),
                    None => pad_start("-", 10),
                };
                let f1 = v["f1"].as_f64().map(|x| format!("{x:.2}")).unwrap_or_else(|| "-".into());
                println!("{name} {:>10} {sp:>9} {ef:>11} {id} {f1:>6}", fmt_seconds(v["elapsedMs"].as_f64().unwrap_or(0.0)));
            }
            Err(e) => println!("{name} {}", ui.paint(ALERT, e)),
        }
    }
}
