use std::time::Instant;

use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::runner;
use crate::ui::{spinner, Ui};

pub fn run(ui: &Ui, project: &Project) -> TwResult<()> {
    let mut cmd = runner::make(project, "build/threadwatch.dll")?;
    let sp = spinner::spinner(ui, "building build/threadwatch.dll", true);
    let t0 = Instant::now();
    let mut lines: Vec<String> = vec![];
    let code = runner::run_streaming(&mut cmd, |l| lines.push(l.text.clone()))?;
    sp.finish_and_clear();
    let secs = t0.elapsed().as_secs_f64();
    match code {
        0 => {
            let warnings = lines.iter().filter(|l| l.contains("warning:")).count();
            ui.info(&format!("{} build/threadwatch.dll built in {secs:.1} s{}", ui.tick(), if warnings > 0 { format!(" ({warnings} warning(s))") } else { String::new() }));
            Ok(())
        }
        130 => Err(TwError::Cancelled),
        c => {
            let tail: Vec<&String> = lines.iter().rev().take(40).collect::<Vec<_>>().into_iter().rev().collect();
            for l in tail {
                eprintln!("{}", if l.contains("error") { ui.paint(crate::ui::ALERT, l) } else { l.clone() });
            }
            Err(TwError::Failed(format!("make failed (exit {c}) after {secs:.1} s")))
        }
    }
}
