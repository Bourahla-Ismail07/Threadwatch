//! `tw bench`: starts the D-08 campaign. Quiet by design: nothing is drawn while a cell is timed; one status
//! line changes only when the harness prints a line between cells.
use crate::cli::BenchArgs;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::runner;
use crate::ui::{spinner, Ui};

pub fn run(ui: &Ui, project: &Project, a: &BenchArgs) -> TwResult<()> {
    let script = project.root.join("experiments").join("run_matrix.py");
    if !script.is_file() {
        return Err(TwError::Failed("experiments/run_matrix.py not found: the benchmark campaign (D-08) is not installed yet".into()));
    }
    let mut args: Vec<String> = vec!["experiments/run_matrix.py".into()];
    if a.resume { args.push("--resume".into()); }
    args.extend(a.extra.iter().cloned());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut cmd = runner::python(project, &refs)?;
    let sp = spinner::spinner(ui, "benchmark campaign running (nothing is drawn while a cell is timed)", false);
    let mut last_err = String::new();
    let code = runner::run_streaming(&mut cmd, |l| {
        let t = l.text.trim();
        if t.is_empty() { return; }
        if l.kind == runner::Kind::Err { last_err = t.to_string(); }
        if ui.anim { sp.set_message(t.to_string()); sp.tick(); } else if !ui.quiet { println!("{t}"); }
    })?;
    sp.finish_and_clear();
    match code {
        0 => {
            let rows = std::fs::read_to_string(project.results_csv()).map(|t| t.lines().count().saturating_sub(1)).unwrap_or(0);
            ui.info(&format!("{} benchmark finished: {rows} rows in {}", ui.tick(), project.cfg.results));
            Ok(())
        }
        130 => Err(TwError::Cancelled),
        c => Err(TwError::Failed(format!("benchmark failed (exit {c}){}", if last_err.is_empty() { String::new() } else { format!(": {last_err}") }))),
    }
}
