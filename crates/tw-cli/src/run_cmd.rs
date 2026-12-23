//! `tw run`: parameters (flags win, menus fill the rest), one run through `threadwatch.runner`, live view.
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::cli::RunArgs;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::modes::{Kind, Mode};
use crate::prompts::datasets::{self, DatasetInfo};
use crate::prompts::last::{self, Last};
use crate::prompts::params::{self, Check};
use crate::prompts::cancelled;
use crate::runner;
use crate::ui::lanes::{self, Header, LiveView, PlainViewer};
use crate::ui::{summary_line, Ui};

#[derive(Debug, Clone)]
pub struct RunParams {
    pub dataset: String,
    pub detector: String,
    pub mode: Mode,
    pub input: String,
    pub window: u32,
    pub stride: u32,
    pub no_ref: bool,
    pub oversub: bool,
}

impl RunParams {
    /// The flags that repeat this run, shown after every menu run.
    pub fn command_line(&self) -> String {
        let mut s = format!("tw run -d {} --detector {} --mode {}", self.dataset, self.detector, self.mode.runner_mode());
        if matches!(self.mode.kind, Kind::Omp | Kind::Hyb) {
            s.push_str(&format!(" -t {}", self.mode.threads));
        }
        if self.mode.needs_mpi() {
            s.push_str(&format!(" --ranks {} --input {}", self.mode.ranks, self.input));
        }
        if self.window != 256 { s.push_str(&format!(" -w {}", self.window)); }
        if self.stride != 1 { s.push_str(&format!(" -s {}", self.stride)); }
        s
    }
}

fn mode_from_parts(kind_token: &str, threads: Option<u32>, ranks: Option<u32>, default_threads: u32) -> Result<Mode, String> {
    let m = Mode::parse(kind_token, threads.unwrap_or(default_threads), ranks.unwrap_or(2))?;
    // an explicit flag overrides a bare mode word, never a number inside a token such as omp4
    let bare = kind_token.chars().all(|c| c.is_alphabetic() || c == '-');
    Ok(match m.kind {
        Kind::Omp if bare => Mode::omp(threads.unwrap_or(default_threads)),
        Kind::Mpi if bare => Mode::mpi(ranks.unwrap_or(2)),
        Kind::Hyb if bare => Mode::hyb(ranks.unwrap_or(2), threads.unwrap_or(2)),
        _ => m,
    })
}

fn select_value<T: Clone + Eq + 'static>(prompt: &str, items: Vec<(T, String, String)>, initial: Option<T>) -> Result<T, TwError> {
    let mut s = cliclack::select(prompt);
    for (v, l, h) in items {
        s = s.item(v, l, h);
    }
    if let Some(i) = initial {
        s = s.initial_value(i);
    }
    cancelled(s.interact())
}

fn ask_count(prompt: &str, choices: &[u32], initial: u32, label: impl Fn(u32) -> String) -> Result<u32, TwError> {
    let mut items: Vec<(u32, String, String)> = choices.iter().map(|c| (*c, c.to_string(), label(*c))).collect();
    items.push((0, "Custom…".into(), String::new()));
    let v = select_value(prompt, items, Some(if choices.contains(&initial) { initial } else { choices[0] }))?;
    if v != 0 {
        return Ok(v);
    }
    let s: String = cancelled(cliclack::input(prompt).validate(|s: &String| s.trim().parse::<u32>().map(|_| ()).map_err(|_| "enter a whole number")).interact())?;
    Ok(s.trim().parse().unwrap_or(1))
}

fn confirm(question: &str, initial: bool) -> Result<bool, TwError> {
    cancelled(cliclack::confirm(question).initial_value(initial).interact())
}

fn dataset_n(list: &[DatasetInfo], name: &str) -> Option<u64> {
    list.iter().find(|d| d.name == name).map(|d| d.n)
}

pub fn resolve(ui: &Ui, project: &Project, a: &RunArgs) -> TwResult<RunParams> {
    let series = datasets::list(&project.data_root());
    let logical = num_cpus::get() as u32;
    let physical = num_cpus::get_physical() as u32;
    let last = last::load();
    let missing: Vec<&str> = [("--dataset", a.dataset.is_none()), ("--detector", a.detector.is_none()), ("--mode", a.mode.is_none())]
        .iter().filter(|(_, m)| *m).map(|(n, _)| *n).collect();

    if !missing.is_empty() && !ui.interactive {
        return Err(TwError::Usage(format!("missing: {}", missing.join(", "))));
    }
    let menu = !missing.is_empty();
    let default_threads = last.threads.unwrap_or(4.min(physical).max(2));
    if menu {
        cancelled(cliclack::intro("tw run"))?;
    }

    let dataset = match &a.dataset {
        Some(d) => d.clone(),
        None => {
            if series.is_empty() {
                return Err(TwError::Failed(format!("no usable series in {} (python -m threadwatch.data synth ...)", project.cfg.data_root)));
            }
            cancelled(datasets::pick(&series, last.dataset.clone()))?
        }
    };
    let n = dataset_n(&series, &dataset);

    let mut detector = a.detector.clone();
    let mut mode: Option<Mode> = match &a.mode {
        Some(t) => Some(mode_from_parts(t, a.threads, a.ranks, default_threads).map_err(TwError::Usage)?),
        None => None,
    };
    loop {
        if detector.is_none() {
            let items = params::DETECTORS.iter().map(|(k, l, h)| (k.to_string(), l.to_string(), h.to_string())).collect();
            detector = Some(select_value("Detector", items, last.detector.clone())?);
        }
        if mode.is_none() {
            let items = params::MODES.iter().map(|(k, l, h)| (k.to_string(), l.to_string(), h.to_string())).collect();
            let kind = select_value("Mode", items, last.mode.clone())?;
            let cores_label = |c: u32| if c == physical { "physical cores".to_string() } else if c == logical { "logical cores".to_string() } else { String::new() };
            let p = if matches!(kind.as_str(), "omp" | "hyb") {
                match a.threads {
                    Some(t) => t,
                    None => ask_count("Threads", &params::thread_choices(physical, logical), default_threads, cores_label)?,
                }
            } else { 1 };
            let q = if matches!(kind.as_str(), "mpi" | "hyb") {
                match a.ranks {
                    Some(q) => q,
                    None => ask_count("Ranks", &params::rank_choices(logical), last.ranks.unwrap_or(2), |_| String::new())?,
                }
            } else { 1 };
            mode = Some(mode_from_parts(&kind, Some(p), Some(q), p).map_err(TwError::Usage)?);
        }
        match params::check_combo(detector.as_deref().unwrap(), mode.unwrap().kind) {
            Ok(()) => break,
            Err(e) if ui.interactive && menu => {
                cancelled(cliclack::log::error(&e))?;
                mode = None;
                if a.mode.is_some() { return Err(TwError::Usage(e)); }
            }
            Err(e) => return Err(TwError::Usage(e)),
        }
    }
    let (detector, mode) = (detector.unwrap(), mode.unwrap());

    let mut input = a.input.clone().unwrap_or_else(|| last.input.clone().unwrap_or_else(|| "file".into()));
    if mode.needs_mpi() && a.input.is_none() && menu {
        let items = vec![("file".to_string(), "file".to_string(), "each rank maps its slice".to_string()), ("scatter".to_string(), "scatter".to_string(), "rank 0 reads, Scatterv".to_string())];
        input = select_value("MPI input", items, Some(input))?;
    }

    let (mut window, mut stride) = (a.window.or(last.window).unwrap_or(project.cfg.window), a.stride.or(last.stride).unwrap_or(project.cfg.stride));
    if menu {
        let n_hint = n.unwrap_or(u64::MAX);
        if a.window.is_none() {
            let s: String = cancelled(cliclack::input("Window length (w)").default_input(&window.to_string())
                .validate(move |s: &String| s.trim().parse::<u32>().map_err(|_| "enter a whole number".to_string()).and_then(|w| params::check_window(w, 1, n_hint))).interact())?;
            window = s.trim().parse().unwrap_or(window);
        }
        if a.stride.is_none() {
            let s: String = cancelled(cliclack::input("Stride (s)").default_input(&stride.to_string())
                .validate(|s: &String| s.trim().parse::<u32>().map_err(|_| "enter a whole number".to_string()).and_then(|v| if v >= 1 { Ok(()) } else { Err("stride must be at least 1".to_string()) })).interact())?;
            stride = s.trim().parse().unwrap_or(stride);
        }
    }
    if let Some(n) = n {
        params::check_window(window, stride, n).map_err(TwError::Usage)?;
    }

    // oversubscription and slow runs: confirm in a menu run, an error (or --allow-oversubscribe) otherwise
    let mut oversub = a.allow_oversubscribe;
    let over = if mode.ranks > 1 { params::check_ranks(mode.ranks, mode.threads, logical) } else { params::check_threads(mode.threads, logical) };
    match over {
        Check::Error(e) => return Err(TwError::Usage(e)),
        Check::Confirm(q) if !oversub => {
            if ui.interactive && menu { oversub = confirm(&q, false)?; }
            if !oversub { return Err(TwError::Usage(format!("{q} Pass --allow-oversubscribe to run anyway."))); }
        }
        _ => {}
    }
    if let (Some(n), true) = (n, ui.interactive && menu)
        && let Check::Confirm(q) = params::check_slow(&detector, mode.kind, n, project.cfg.slow_cap)
            && !confirm(&q, false)? { return Err(TwError::Cancelled); }

    let p = RunParams { dataset, detector, mode, input, window, stride, no_ref: a.no_ref, oversub };
    if menu {
        cancelled(cliclack::note("Summary", format!("{} · {} · {} · w={} · s={}\nEquivalent command: {}", p.dataset, p.detector, p.mode, p.window, p.stride, p.command_line())))?;
        if !confirm("Start the run?", true)? { return Err(TwError::Cancelled); }
    }
    last::save(&Last {
        dataset: Some(p.dataset.clone()), detector: Some(p.detector.clone()), mode: Some(p.mode.runner_mode().into()),
        threads: Some(p.mode.threads.max(1)), ranks: Some(p.mode.ranks.max(1)), input: Some(p.input.clone()), window: Some(p.window), stride: Some(p.stride),
    });
    Ok(p)
}

pub fn run_dir(project: &Project) -> PathBuf {
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    project.runs_root().join(format!("tw-{ms}"))
}

pub struct RaceRef<'a> {
    pub ref_scores: &'a Path,
    pub t1_ms: f64,
}

/// Starts the runner for `p`. `save_scores` / `reference` are used by `tw race`.
pub fn runner_command(project: &Project, p: &RunParams, dir: &Path, save_scores: Option<&Path>, reference: Option<&RaceRef>) -> TwResult<std::process::Command> {
    let mut args: Vec<String> = vec!["-m".into(), "threadwatch.runner".into(), "-d".into(), p.dataset.clone(), "--detector".into(), p.detector.clone(),
        "--mode".into(), p.mode.runner_mode().into(), "-t".into(), p.mode.threads.to_string(), "-q".into(), p.mode.ranks.to_string(),
        "--input".into(), p.input.clone(), "-w".into(), p.window.to_string(), "-s".into(), p.stride.to_string(),
        "--root".into(), project.data_root().display().to_string(), "--progress".into(), dir.join("progress.bin").display().to_string()];
    if p.oversub { args.push("--allow-oversubscribe".into()); }
    if let Some(m) = project.mpiexec() { args.extend(["--mpiexec".into(), m.display().to_string()]); }
    match reference {
        Some(r) => {
            args.extend(["--t1-ms".into(), r.t1_ms.to_string()]);
            if matches!(p.mode.kind, Kind::Omp | Kind::Mpi | Kind::Hyb) {
                args.extend(["--ref-scores".into(), r.ref_scores.display().to_string()]);
            }
        }
        None => {
            if !p.no_ref && matches!(p.mode.kind, Kind::Omp | Kind::Mpi | Kind::Hyb) { args.push("--vs-c1".into()); }
        }
    }
    if let Some(s) = save_scores { args.extend(["--save-scores".into(), s.display().to_string()]); }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    Ok(runner::python(project, &refs)?)
}

/// One run with the chosen viewer; returns the runner's JSON result.
pub fn execute(ui: &Ui, project: &Project, p: &RunParams, save_scores: Option<&Path>, reference: Option<&RaceRef>, viewer: Option<&mut dyn lanes::Viewer>) -> TwResult<Value> {
    let dir = run_dir(project);
    std::fs::create_dir_all(&dir).map_err(TwError::from)?;
    let mut cmd = runner_command(project, p, &dir, save_scores, reference)?;
    let mut running = runner::spawn(&mut cmd)?;
    let waiting = if p.no_ref || reference.is_some() || !matches!(p.mode.kind, Kind::Omp | Kind::Mpi | Kind::Hyb) { "starting" } else { "running the C-1 reference first" };
    let outcome = match viewer {
        Some(v) => lanes::watch(&mut running, &dir, v),
        None if ui.anim && ui.tty && !ui.quiet => {
            let mut v = LiveView::start(ui, Header { mode: p.mode, dataset: p.dataset.clone(), detector: p.detector.clone(), waiting_note: waiting.into() });
            lanes::watch(&mut running, &dir, &mut v)
        }
        None => {
            let mut v = PlainViewer::new(ui, &p.mode.label());
            lanes::watch(&mut running, &dir, &mut v)
        }
    };
    let _ = std::fs::remove_dir_all(&dir);
    if outcome.cancelled {
        return Err(TwError::Cancelled);
    }
    match outcome.result {
        Some(v) if v["status"] == "ok" => Ok(v),
        Some(v) => Err(TwError::Failed(v["message"].as_str().unwrap_or("run failed").to_string())),
        None => Err(TwError::Failed(format!("runner exited with code {}: {}", outcome.code, outcome.stderr_tail.last().cloned().unwrap_or_default()))),
    }
}

pub fn run(ui: &Ui, project: &Project, a: &RunArgs) -> TwResult<()> {
    let p = resolve(ui, project, a)?;
    let res = execute(ui, project, &p, None, None, None)?;
    if ui.json {
        println!("{res}");
    } else if ui.anim && ui.utf8 && !ui.quiet {
        result_box(ui, &p, &res);
    } else {
        println!("{}", summary_line(ui, &res));
        if !ui.quiet {
            println!("{}", ui.dim(&format!("{} {} · {} flags above threshold {:.3} · {} windows", p.dataset, p.detector, res["flags"], res["threshold"].as_f64().unwrap_or(0.0), res["windows"])));
        }
    }
    Ok(())
}

/// The Panel result box shown after an animated run (plain runs keep the one-line summary).
fn result_box(ui: &Ui, p: &RunParams, r: &Value) {
    use crate::ui::{bold_seg, boxed, fmt_seconds, plain_seg, seg, ALERT, MUTED, OK};
    let mut r1 = vec![seg("✔ ", Some(OK)), plain_seg("done "), bold_seg(fmt_seconds(r["elapsedMs"].as_f64().unwrap_or(0.0)))];
    if let Some(sp) = r["speedup"].as_f64() {
        r1.extend([plain_seg(" · speed-up "), bold_seg(format!("{sp:.1}x")), plain_seg(" vs C-1")]);
    }
    if let Some(e) = r["efficiency"].as_f64() {
        r1.extend([plain_seg(" · efficiency "), bold_seg(format!("{e:.0}%"))]);
    }
    let mut r2 = vec![];
    if let Some(f1) = r["f1"].as_f64() {
        r2.push(plain_seg(format!("F1 {f1:.2}")));
    }
    match r["identical"].as_bool() {
        Some(true) => r2.extend([plain_seg(if r2.is_empty() { "" } else { ", " }), seg("identical to sequential", Some(OK))]),
        Some(false) => r2.extend([plain_seg(if r2.is_empty() { "" } else { ", " }), seg("differs from sequential", Some(ALERT))]),
        None => {}
    }
    let r3 = vec![seg(format!("{} {} {} {} flags above threshold {:.3} {} {} windows", p.dataset, p.detector, ui.dot(), r["flags"], r["threshold"].as_f64().unwrap_or(0.0), ui.dot(), r["windows"]), Some(MUTED))];
    let mut rows = vec![r1];
    if !r2.is_empty() {
        rows.push(r2);
    }
    rows.push(r3);
    for line in boxed(ui, "Result", rows, 72, Some(OK)) {
        println!("{}", ui.render_row(&line));
    }
}
