//! Runs the `tw` binary for commands that start no run and send no signal.
use assert_cmd::Command;

fn tw() -> Command {
    let mut c = Command::cargo_bin("tw").unwrap();
    c.env("TW_CONFIG_DIR", std::env::temp_dir().join("tw-test-cfg")).env_remove("NO_COLOR");
    c
}

fn project() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("tw.toml"), "").unwrap();
    d
}

#[test]
fn help_overview_and_exit_zero() {
    let out = tw().arg("--help").assert().success().get_output().stdout.clone();
    let t = String::from_utf8(out).unwrap();
    for w in ["SETUP", "VERIFY", "RUN", "INSPECT", "doctor", "race", "bench", "EXIT CODES"] {
        assert!(t.contains(w), "{w}");
    }
    tw().args(["help"]).assert().success();
    let out = tw().args(["help", "run"]).assert().success().get_output().stdout.clone();
    assert!(String::from_utf8(out).unwrap().contains("--dataset"));
}

#[test]
fn per_command_help_has_examples() {
    for c in ["doctor", "build", "test", "run", "race", "bench", "results", "serve", "version", "completions"] {
        let out = tw().args([c, "--help"]).assert().success().get_output().stdout.clone();
        let t = String::from_utf8(out).unwrap();
        assert!(t.contains("USAGE") && t.contains("EXAMPLES"), "{c}");
    }
}

#[test]
fn unknown_command_suggests_and_exits_two() {
    let out = tw().arg("runn").assert().code(2).get_output().stderr.clone();
    assert!(String::from_utf8(out).unwrap().contains("run"));
}

#[test]
fn run_without_flags_reports_what_is_missing() {
    let d = project();
    let out = tw().current_dir(d.path()).args(["run", "--yes"]).assert().code(2).get_output().stderr.clone();
    let t = String::from_utf8(out).unwrap();
    assert!(t.contains("missing") && t.contains("--dataset") && t.contains("--detector") && t.contains("--mode"), "{t}");
}

#[test]
fn run_rejects_a_forbidden_pair_before_starting_anything() {
    let d = project();
    let out = tw().current_dir(d.path()).args(["run", "-d", "x", "--detector", "iforest", "--mode", "mpi", "--yes"]).assert().code(2).get_output().stderr.clone();
    assert!(String::from_utf8(out).unwrap().contains("Isolation Forest"));
}

#[test]
fn outside_a_project_commands_fail_cleanly() {
    let d = tempfile::tempdir().unwrap();
    let out = tw().current_dir(d.path()).arg("build").assert().code(1).get_output().stderr.clone();
    assert!(String::from_utf8(out).unwrap().contains("not inside a Threadwatch project"));
}

#[test]
fn results_and_bench_explain_what_is_missing() {
    let d = project();
    let o = tw().current_dir(d.path()).arg("results").assert().code(1).get_output().stderr.clone();
    assert!(String::from_utf8(o).unwrap().contains("no results yet"));
    let o = tw().current_dir(d.path()).arg("bench").assert().code(1).get_output().stderr.clone();
    assert!(String::from_utf8(o).unwrap().contains("run_matrix.py"));
}

#[test]
fn results_prints_a_table_from_a_csv() {
    let d = project();
    std::fs::create_dir_all(d.path().join("experiments/out")).unwrap();
    std::fs::write(d.path().join("experiments/out/results.csv"),
        "dataset,n,detector,mode,q_ranks,p_threads,total_s,identical,status,repeat\nsyn_1M,1000000,mad,C-1,1,1,4.0,True,ok,1\nsyn_1M,1000000,mad,OMP,1,4,1.0,True,ok,1\n").unwrap();
    let out = tw().current_dir(d.path()).args(["results", "--plain"]).assert().success().get_output().stdout.clone();
    let t = String::from_utf8(out).unwrap();
    assert!(t.contains("OMP-4") && t.contains("4.0x") && t.contains("100%"), "{t}");
    let j = tw().current_dir(d.path()).args(["results", "--json"]).assert().success().get_output().stdout.clone();
    let v: serde_json::Value = serde_json::from_slice(&j).unwrap();
    assert_eq!(v.as_array().unwrap().len(), 2);
}

#[test]
fn version_is_fast_and_needs_no_python() {
    let d = project();
    let t0 = std::time::Instant::now();
    let out = tw().current_dir(d.path()).arg("version").assert().success().get_output().stdout.clone();
    assert!(String::from_utf8(out).unwrap().starts_with("tw "));
    assert!(t0.elapsed() < std::time::Duration::from_millis(2000));
}

#[test]
fn completions_exist_for_every_shell() {
    for sh in ["powershell", "bash", "zsh", "fish"] {
        let out = tw().args(["completions", sh]).assert().success().get_output().stdout.clone();
        assert!(String::from_utf8(out).unwrap().contains("tw"), "{sh}");
    }
}

#[test]
fn piped_output_has_no_colour_codes() {
    let out = tw().args(["--help"]).assert().success().get_output().stdout.clone();
    assert!(!String::from_utf8(out).unwrap().contains('\x1b'));
}

#[test]
fn shell_reads_commands_from_a_pipe_without_banner_or_prompt() {
    let d = project();
    let out = tw().current_dir(d.path()).arg("shell").write_stdin("# a comment\n\nversion\ntw version\nexit\nversion\n")
        .assert().success().get_output().stdout.clone();
    let t = String::from_utf8(out).unwrap();
    assert_eq!(t.lines().filter(|l| l.starts_with("tw ")).count(), 2, "two version runs, nothing after exit: {t}");
    assert!(!t.contains("threadwatch-cli>") && !t.contains("THREADWATCH"));
}

#[test]
fn shell_survives_errors_and_understands_help_aliases() {
    let d = project();
    let out = tw().current_dir(d.path()).arg("shell").write_stdin("nonsense\n-help\nhelp run\nrun --detector nothing\nversion\n")
        .assert().success().get_output().clone();
    let (so, se) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
    assert!(se.contains("unrecognized subcommand") || se.contains("nonsense"), "{se}");
    assert!(so.contains("SETUP") && so.contains("USAGE"), "overview after -help");
    assert!(so.contains("EXAMPLES"), "help run");
    assert!(se.contains("invalid value"), "{se}");
    assert!(so.lines().any(|l| l.starts_with("tw ")), "version still ran after the errors");
}

#[test]
fn shell_cannot_be_nested_and_tw_without_a_terminal_still_prints_the_overview() {
    let d = project();
    let out = tw().current_dir(d.path()).arg("shell").write_stdin("shell\nexit\n").assert().success().get_output().stdout.clone();
    assert!(String::from_utf8(out).unwrap().contains("already in the shell"));
    let out = tw().current_dir(d.path()).assert().success().get_output().stdout.clone();
    assert!(String::from_utf8(out).unwrap().contains("SETUP"), "no terminal: the overview, not a shell");
}
