//! `tw test`: pytest with live progress parsed from `-v` lines, then the mpiexec tests, then one summary table.
use std::time::Instant;

use crate::cli::TestArgs;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::runner;
use crate::ui::{spinner, Ui};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    Failed,
    Skipped,
    XFail,
    XPass,
    Error,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Counts {
    pub passed: u32,
    pub failed: u32,
    pub skipped: u32,
    pub xfailed: u32,
    pub xpassed: u32,
    pub errors: u32,
}

impl Counts {
    pub fn add(&mut self, o: &Counts) {
        self.passed += o.passed;
        self.failed += o.failed;
        self.skipped += o.skipped;
        self.xfailed += o.xfailed;
        self.xpassed += o.xpassed;
        self.errors += o.errors;
    }
    pub fn ok(&self) -> bool {
        self.failed == 0 && self.errors == 0
    }
}

/// `tests/python/test_x.py::test_y[param] PASSED  [ 45%]` -> (test id, outcome, percent).
pub fn parse_pytest_line(s: &str) -> Option<(String, Outcome, u8)> {
    let (id, rest) = s.split_once("::")?;
    let words: Vec<&str> = rest.split_whitespace().collect();
    let pos = words.iter().position(|w| matches!(*w, "PASSED" | "FAILED" | "SKIPPED" | "XFAIL" | "XPASS" | "ERROR"))?;
    let outcome = match words[pos] {
        "PASSED" => Outcome::Passed,
        "FAILED" => Outcome::Failed,
        "SKIPPED" => Outcome::Skipped,
        "XFAIL" => Outcome::XFail,
        "XPASS" => Outcome::XPass,
        _ => Outcome::Error,
    };
    let pct = s.rsplit_once('[').and_then(|(_, p)| p.trim_end_matches(']').trim().strip_suffix('%')).and_then(|n| n.trim().parse::<u8>().ok()).unwrap_or(0);
    let name = format!("{id}::{}", words[..pos].join(" "));
    Some((name, outcome, pct))
}

/// `=== 1 failed, 2 passed, 1 skipped in 0.5s ===` or `16 failed, 30 passed, 4 skipped in 21.37s`.
pub fn parse_summary(s: &str) -> Option<Counts> {
    let t = s.trim().trim_matches('=').trim();
    let (counts, _time) = t.rsplit_once(" in ")?;
    let mut c = Counts::default();
    let mut any = false;
    for part in counts.split(", ") {
        let mut it = part.split_whitespace();
        let (Some(n), Some(word)) = (it.next().and_then(|n| n.parse::<u32>().ok()), it.next()) else { continue };
        match word {
            "passed" => c.passed = n,
            "failed" => c.failed = n,
            "skipped" => c.skipped = n,
            "xfailed" => c.xfailed = n,
            "xpassed" => c.xpassed = n,
            "error" | "errors" => c.errors = n,
            _ => continue,
        }
        any = true;
    }
    any.then_some(c)
}

pub const SDK_FILES: [&str; 7] = ["test_sdk_equivalence.py", "test_sdk_errors.py", "test_determinism.py", "test_progress.py", "test_scaling_smoke.py", "test_hello.py", "test_cores.py"];

struct Step {
    name: String,
    counts: Counts,
    code: i32,
    secs: f64,
    failures: Vec<String>,
}

fn pytest_args(project: &Project, sdk: bool, py: bool) -> Vec<String> {
    let dir = project.root.join("tests").join("python");
    let mut a: Vec<String> = vec!["-m".into(), "pytest".into(), "-v".into(), "-p".into(), "no:cacheprovider".into(), "--color=no".into()];
    let existing: Vec<String> = SDK_FILES.iter().filter(|f| dir.join(f).is_file()).map(|f| format!("tests/python/{f}")).collect();
    match (sdk, py) {
        (true, true) => a.push("tests/python".into()),
        (true, false) => a.extend(existing),
        (false, true) => {
            a.push("tests/python".into());
            for f in existing {
                a.push(format!("--ignore={f}"));
            }
        }
        (false, false) => {}
    }
    a
}

fn run_pytest(ui: &Ui, project: &Project, name: &str, args: Vec<String>, mpi_ranks: Option<u32>) -> TwResult<Step> {
    let t0 = Instant::now();
    let (mut cmd, label) = match mpi_ranks {
        None => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            (runner::python(project, &refs)?, name.to_string())
        }
        Some(n) => {
            let mpiexec = project.mpiexec().ok_or_else(|| TwError::Failed("mpiexec not found (install MS-MPI or set `mpiexec` in tw.toml)".into()))?;
            let py = project.python().ok_or_else(|| TwError::Failed("python not found".into()))?;
            let mut c = std::process::Command::new(mpiexec);
            c.args(["-n", &n.to_string()]).arg(py).args(["-m", "pytest", "tests/mpi", "-q", "-p", "no:cacheprovider", "--color=no"])
                .current_dir(&project.root).env("PYTHONUNBUFFERED", "1").env("PYTHONPATH", project.root.join("python"));
            (c, name.to_string())
        }
    };
    let bar = spinner::bar(ui, 100, &label);
    let (mut counts, mut summary, mut failures) = (Counts::default(), None, Vec::new());
    let code = runner::run_streaming(&mut cmd, |l| {
        if let Some((id, outcome, pct)) = parse_pytest_line(&l.text) {
            bar.set_position(u64::from(pct));
            match outcome {
                Outcome::Passed => counts.passed += 1,
                Outcome::Failed => {
                    counts.failed += 1;
                    failures.push(id);
                }
                Outcome::Skipped => counts.skipped += 1,
                Outcome::XFail => counts.xfailed += 1,
                Outcome::XPass => counts.xpassed += 1,
                Outcome::Error => {
                    counts.errors += 1;
                    failures.push(id);
                }
            }
        } else if let Some(c) = parse_summary(&l.text) {
            summary = Some(c);
        } else if let Some(rest) = l.text.strip_prefix("FAILED ") {
            let id = rest.split(" - ").next().unwrap_or(rest).to_string();
            if !failures.contains(&id) {
                failures.push(id);
            }
        }
    })?;
    bar.finish_and_clear();
    if code == 130 {
        return Err(TwError::Cancelled);
    }
    // pytest's own summary line is the truth (the MPI runs print dots only, and every rank prints it)
    let counts = summary.unwrap_or(counts);
    Ok(Step { name: label, counts, code, secs: t0.elapsed().as_secs_f64(), failures })
}

pub fn run(ui: &Ui, project: &Project, args: &TestArgs) -> TwResult<()> {
    let (mut sdk, mut py, mut mpi) = (args.sdk, args.py, args.mpi);
    if args.all || (!sdk && !py && !mpi) {
        (sdk, py, mpi) = (true, true, true);
    }
    let mut steps = vec![];
    if sdk || py {
        let name = match (sdk, py) { (true, true) => "python (sdk + py)", (true, false) => "sdk", _ => "python" };
        steps.push(run_pytest(ui, project, name, pytest_args(project, sdk, py), None)?);
    }
    if mpi {
        for n in [2u32, 4] {
            steps.push(run_pytest(ui, project, &format!("mpi -n {n}"), vec![], Some(n))?);
        }
    }
    let mut total = Counts::default();
    let mut worst = 0;
    if !ui.json {
        println!("{:<20} {:>7} {:>7} {:>8} {:>8}", "step", "passed", "failed", "skipped", "time");
    }
    for s in &steps {
        total.add(&s.counts);
        if s.code != 0 || !s.counts.ok() {
            worst = 1;
        }
        if !ui.json {
            let mark = if s.code == 0 && s.counts.ok() { ui.tick() } else { ui.cross() };
            println!("{:<20} {:>7} {:>7} {:>8} {:>7.1}s  {mark}", s.name, s.counts.passed, s.counts.failed + s.counts.errors, s.counts.skipped, s.secs);
        }
    }
    if ui.json {
        let rows: Vec<_> = steps.iter().map(|s| serde_json::json!({"step": s.name, "passed": s.counts.passed, "failed": s.counts.failed + s.counts.errors, "skipped": s.counts.skipped, "exit": s.code, "seconds": s.secs, "failures": s.failures})).collect();
        println!("{}", serde_json::Value::Array(rows));
    } else {
        for s in &steps {
            for f in &s.failures {
                println!("  {} {f}", ui.cross());
            }
        }
        ui.info(&format!("total: {} passed, {} failed, {} skipped", total.passed, total.failed + total.errors, total.skipped));
    }
    if worst != 0 { Err(TwError::Failed("some tests failed".into())) } else { Ok(()) }
}
