//! One place that turns a list of arguments into a command and an exit code. The normal command line and the
//! interactive shell both use it, so a command behaves the same in both.
use clap::{CommandFactory, Parser};

use crate::cli::{overview, Cli, Cmd};
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::{bench_cmd, build_cmd, doctor, prompts, race_cmd, results_cmd, run_cmd, serve_cmd, shell_cmd, test_cmd};
use crate::ui::Ui;

pub fn print_command_help(name: &str) -> i32 {
    match Cli::command().try_get_matches_from(["tw", name, "--help"]) {
        Err(e) => {
            let _ = e.print();
            if e.use_stderr() { 2 } else { 0 }
        }
        Ok(_) => 0,
    }
}

fn project() -> TwResult<Project> {
    Project::discover().map_err(TwError::Failed)
}

/// Runs `tw <args>` and returns the exit code. `in_shell` is true when called from the interactive shell:
/// then a command never ends the process and `shell` cannot be nested.
pub fn run_args(args: &[String], in_shell: bool) -> i32 {
    let cli = match Cli::try_parse_from(std::iter::once("tw".to_string()).chain(args.iter().cloned())) {
        Ok(c) => c,
        Err(e) => {
            // `tw -h` / `tw --help` (no command) shows the grouped overview; `tw run --help` keeps clap's own page
            let top_level = args.first().is_none_or(|a| a.starts_with('-'));
            if e.kind() == clap::error::ErrorKind::DisplayHelp && top_level {
                print!("{}", overview(&Ui::detect(false, false, false, false, false)));
                return 0;
            }
            let _ = e.print();
            return if e.use_stderr() { 2 } else { 0 }; // a mistyped command suggests the closest one
        }
    };
    let g = &cli.global;
    let ui = Ui::detect(g.no_anim, g.plain, g.json, g.yes, g.quiet);
    if matches!(&cli.command, Some(Cmd::Help { command }) if command.is_empty()) {
        print!("{}", overview(&ui));
        return 0;
    }
    if let Some(Cmd::Help { command }) = &cli.command {
        return print_command_help(&command[0]);
    }
    if let Some(Cmd::Completions { shell }) = &cli.command {
        clap_complete::generate(*shell, &mut Cli::command(), "tw", &mut std::io::stdout());
        return 0;
    }
    if matches!(&cli.command, Some(Cmd::Shell)) && in_shell {
        ui.info("already in the shell (type exit to leave)");
        return 0;
    }
    match dispatch(&ui, &cli) {
        Ok(()) => 0,
        Err(TwError::Cancelled) => {
            if !ui.json && !ui.quiet {
                eprintln!("{}", ui.dim("cancelled"));
            }
            130
        }
        Err(e) => {
            ui.error(&e.to_string());
            e.code()
        }
    }
}

fn dispatch(ui: &Ui, cli: &Cli) -> TwResult<()> {
    let Some(cmd) = &cli.command else {
        if !ui.interactive {
            print!("{}", overview(ui));
            return Ok(());
        }
        return shell_cmd::run(ui);
    };
    match cmd {
        Cmd::Shell => shell_cmd::run(ui),
        Cmd::Version(a) => doctor::version(ui, Project::discover().ok().as_ref(), a.deep),
        Cmd::Doctor => doctor::run(ui, &project()?),
        Cmd::Build => build_cmd::run(ui, &project()?),
        Cmd::Test(a) => test_cmd::run(ui, &project()?, a),
        Cmd::Run(a) => run_cmd::run(ui, &project()?, a),
        Cmd::Race(a) => race_cmd::run(ui, &project()?, a),
        Cmd::Bench(a) => bench_cmd::run(ui, &project()?, a),
        Cmd::Results(a) => results_cmd::run(ui, &project()?, a),
        Cmd::Serve(a) => serve_cmd::run(ui, &project()?, a),
        Cmd::Help { .. } | Cmd::Completions { .. } => Ok(()),
    }
}

/// The old one-shot menu, still reachable from the shell as `menu`.
pub fn main_menu(ui: &Ui) -> TwResult<()> {
    let choice: &str = prompts::cancelled(cliclack::select("What do you want to do?")
        .item("doctor", "Doctor", "check the toolchain")
        .item("build", "Build", "threadwatch.dll")
        .item("test", "Test", "SDK, Python, MPI")
        .item("run", "Run", "one detection with a live view")
        .item("race", "Race", "modes one after another")
        .item("bench", "Bench", "the benchmark campaign")
        .item("results", "Results", "tables from results.csv")
        .item("serve", "Serve", "the web dashboard")
        .item("help", "Help", "commands and examples")
        .interact())?;
    let p = project;
    match choice {
        "doctor" => doctor::run(ui, &p()?),
        "build" => build_cmd::run(ui, &p()?),
        "test" => {
            let sel: Vec<&str> = prompts::cancelled(cliclack::multiselect("Tests to run").required(true)
                .item("sdk", "SDK", "C kernels, determinism, counters").item("py", "Python", "data, detectors, service, runner").item("mpi", "MPI", "mpiexec -n 2 and 4")
                .initial_values(vec!["sdk", "py", "mpi"]).interact())?;
            test_cmd::run(ui, &p()?, &crate::cli::TestArgs { sdk: sel.contains(&"sdk"), py: sel.contains(&"py"), mpi: sel.contains(&"mpi"), all: false })
        }
        "run" => run_cmd::run(ui, &p()?, &Default::default()),
        "race" => race_cmd::run(ui, &p()?, &Default::default()),
        "bench" => bench_cmd::run(ui, &p()?, &Default::default()),
        "results" => results_cmd::run(ui, &p()?, &Default::default()),
        "serve" => serve_cmd::run(ui, &p()?, &Default::default()),
        _ => {
            print!("{}", overview(ui));
            Ok(())
        }
    }
}
