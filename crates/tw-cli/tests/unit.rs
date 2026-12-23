//! Pure logic only: no process is started, no signal is sent.
use std::io::Write;

use clap::CommandFactory;
use tw_cli::cli::{overview, Cli, GROUPS};
use tw_cli::config::{find_root, parse_config};
use tw_cli::modes::{parse_list, slot_blocks, split, Kind, Mode};
use tw_cli::progress::{read_meta, Progress};
use tw_cli::prompts::datasets;
use tw_cli::prompts::params::{self, Check};
use tw_cli::results_cmd::summarise;
use tw_cli::runner::is_safe_pid;
use tw_cli::test_cmd::{parse_pytest_line, parse_summary, Counts, Outcome};
use tw_cli::ui::{summary_line, thousands, Ui};

#[test]
fn pytest_lines_are_parsed() {
    let (id, o, pct) = parse_pytest_line("tests/python/test_x.py::test_a[syn_1M] PASSED                      [ 45%]").unwrap();
    assert_eq!((id.as_str(), o, pct), ("tests/python/test_x.py::test_a[syn_1M]", Outcome::Passed, 45));
    assert_eq!(parse_pytest_line("tests/a.py::t FAILED [100%]").unwrap().1, Outcome::Failed);
    assert_eq!(parse_pytest_line("tests/a.py::t SKIPPED (no data) [ 3%]").unwrap().1, Outcome::Skipped);
    assert!(parse_pytest_line("collected 12 items").is_none());
    assert!(parse_pytest_line("").is_none());
}

#[test]
fn pytest_summaries_are_parsed() {
    let c = parse_summary("======== 1 failed, 2 passed, 1 skipped in 0.50s ========").unwrap();
    assert_eq!(c, Counts { passed: 2, failed: 1, skipped: 1, ..Default::default() });
    let c = parse_summary("16 failed, 30 passed, 4 skipped in 21.37s").unwrap();
    assert_eq!((c.passed, c.failed, c.skipped), (30, 16, 4));
    assert_eq!(parse_summary("56 passed in 1.10s").unwrap().passed, 56);
    assert!(parse_summary("56 passed in 1.10s").unwrap().ok());
    assert!(!parse_summary("1 error in 0.1s").unwrap().ok());
    assert!(parse_summary("no summary here").is_none());
}

#[test]
fn progress_reader_sums_counters_at_64_byte_stride() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("progress.bin");
    let mut buf = vec![0u8; 4 * 64];
    for (slot, v) in [(0usize, 100i64), (1, 250), (3, 7)] {
        buf[slot * 64..slot * 64 + 8].copy_from_slice(&v.to_le_bytes());
    }
    std::fs::File::create(&path).unwrap().write_all(&buf).unwrap();
    let p = Progress::open(&path).unwrap();
    assert_eq!(p.slots(), 4);
    assert_eq!(p.all(), vec![100, 250, 0, 7]);
    assert_eq!(p.total(), 357);
    assert_eq!(p.done(99), 0);
    std::fs::write(dir.path().join("short.bin"), [0u8; 10]).unwrap();
    assert!(Progress::open(&dir.path().join("short.bin")).is_err());
    std::fs::write(dir.path().join("meta.json"), r#"{"label":"OMP-2","windows":1000,"slots":2,"ranks":1,"threads":2}"#).unwrap();
    let m = read_meta(&dir.path().join("meta.json")).unwrap();
    assert_eq!((m.label.as_str(), m.windows, m.slots), ("OMP-2", 1000, 2));
    assert!(read_meta(&dir.path().join("nope.json")).is_none());
}

#[test]
fn config_defaults_and_overrides() {
    let c = parse_config("").unwrap();
    assert_eq!((c.window, c.stride, c.port, c.data_root.as_str()), (256, 1, 8000, "data/series"));
    let c = parse_config("port = 8100\nwindow = 128\nmpiexec = 'C:\\\\mpi\\\\mpiexec.exe'").unwrap();
    assert_eq!((c.port, c.window), (8100, 128));
    assert!(c.mpiexec.unwrap().contains("mpiexec"));
    assert!(parse_config("port = 'abc'").is_err());
}

#[test]
fn project_root_is_found_from_a_subfolder() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("pyproject.toml"), "").unwrap();
    std::fs::write(dir.path().join("Makefile"), "").unwrap();
    let sub = dir.path().join("a").join("b");
    std::fs::create_dir_all(&sub).unwrap();
    assert_eq!(find_root(&sub).unwrap(), dir.path());
    let other = tempfile::tempdir().unwrap();
    assert!(find_root(other.path()).is_none());
}

#[test]
fn mode_tokens_labels_and_blocks() {
    assert_eq!(Mode::parse("omp4", 2, 2).unwrap(), Mode::omp(4));
    assert_eq!(Mode::parse("OMP-8", 2, 2).unwrap().label(), "OMP-8");
    assert_eq!(Mode::parse("hyb2x4", 2, 2).unwrap(), Mode::hyb(2, 4));
    assert_eq!(Mode::parse("HYB-2×2", 2, 2).unwrap().label(), "HYB-2×2");
    assert_eq!(Mode::parse("c-1", 2, 2).unwrap().kind, Kind::C1);
    assert!(Mode::parse("gpu", 2, 2).is_err());
    assert!(Mode::parse("omp0", 2, 2).is_err());
    assert_eq!(parse_list("c1,omp2,mpi4,hyb2x2").unwrap().len(), 4);
    assert_eq!(split(10, 4), vec![3, 3, 2, 2]);
    // 4 ranks x 2 threads over 100 windows: ranks 25 each, threads 13/12
    let b = slot_blocks(100, 4, 2, 8);
    assert_eq!(b.len(), 8);
    assert_eq!(b.iter().sum::<u64>(), 100);
    assert_eq!(&b[..2], &[13, 12]);
    // one counter (Isolation Forest, PY-SEQ): a single block
    assert_eq!(slot_blocks(100, 1, 4, 1), vec![100]);
}

#[test]
fn prompt_rules() {
    assert_eq!(params::thread_choices(8, 12), vec![1, 2, 4, 8, 12]);
    assert_eq!(params::thread_choices(2, 2), vec![1, 2]);
    assert_eq!(params::rank_choices(12), vec![2, 4, 8]);
    assert_eq!(params::check_threads(4, 12), Check::Ok);
    assert!(matches!(params::check_threads(13, 12), Check::Confirm(_)));
    assert!(matches!(params::check_threads(0, 12), Check::Error(_)));
    assert!(matches!(params::check_ranks(4, 4, 12), Check::Confirm(_)));
    assert_eq!(params::check_ranks(2, 4, 12), Check::Ok);
    assert!(params::check_window(256, 1, 100).is_err());
    assert!(params::check_window(1, 1, 100).is_err());
    assert!(params::check_window(32, 0, 100).is_err());
    assert!(params::check_window(32, 1, 100).is_ok());
    assert!(matches!(params::check_slow("iforest", Kind::Omp, 5_000_000, 2_000_000), Check::Confirm(_)));
    assert!(matches!(params::check_slow("mad", Kind::PySeq, 5_000_000, 2_000_000), Check::Confirm(_)));
    assert_eq!(params::check_slow("mad", Kind::Omp, 5_000_000, 2_000_000), Check::Ok);
    assert!(params::check_combo("iforest", Kind::Mpi).is_err());
    assert!(params::check_combo("iforest", Kind::Omp).is_ok());
    assert!(params::check_combo("kmeans", Kind::PySeq).is_err());
}

#[test]
fn dataset_listing_hides_inconsistent_entries() {
    let d = tempfile::tempdir().unwrap();
    let w = |name: &str, n: u64, f32_samples: usize, labels: Option<usize>| {
        std::fs::write(d.path().join(format!("{name}.json")), format!(r#"{{"name":"{name}","n":{n},"source":"synthetic"}}"#)).unwrap();
        std::fs::write(d.path().join(format!("{name}.f32")), vec![0u8; 4 * f32_samples]).unwrap();
        if let Some(l) = labels { std::fs::write(d.path().join(format!("{name}.labels.u8")), vec![0u8; l]).unwrap(); }
    };
    w("good", 100, 100, Some(100));
    w("nolabels", 50, 50, None);
    w("short", 100, 90, Some(100));       // .f32 too small
    w("badlabels", 100, 100, Some(7));    // labels of the wrong length
    std::fs::write(d.path().join("orphan.json"), r#"{"name":"orphan","n":10,"source":"x"}"#).unwrap();   // no .f32
    let list = datasets::list(d.path());
    let names: Vec<&str> = list.iter().map(|x| x.name.as_str()).collect();
    assert_eq!(names, vec!["nolabels", "good"]);
    assert!(list[0].describe().contains("no labels") && list[1].describe().contains("labelled"));
    assert!(datasets::list(&d.path().join("missing")).is_empty());
}

#[test]
fn results_are_summarised_as_medians_against_c1() {
    let csv = "dataset,n,detector,mode,q_ranks,p_threads,total_s,identical,status,repeat\n\
syn_5M,5000000,mad,C-1,1,1,10.0,True,ok,1\nsyn_5M,5000000,mad,C-1,1,1,12.0,True,ok,2\nsyn_5M,5000000,mad,C-1,1,1,11.0,True,ok,3\n\
syn_5M,5000000,mad,C-1,1,1,99.0,True,ok,0\n\
syn_5M,5000000,mad,OMP,1,4,3.0,True,ok,1\nsyn_5M,5000000,mad,OMP,1,4,2.0,True,ok,2\nsyn_5M,5000000,mad,OMP,1,4,50.0,True,failed,3\n\
syn_5M,5000000,zscore,C-1,1,1,1.0,True,ok,1\n";
    let all = summarise(csv, None, None).unwrap();
    let c1 = all.iter().find(|c| c.detector == "mad" && c.label == "C-1").unwrap();
    assert_eq!((c1.median_s, c1.runs), (11.0, 3));                // warm-up (repeat 0) left out
    let omp = all.iter().find(|c| c.label == "OMP-4").unwrap();
    assert_eq!((omp.median_s, omp.runs), (2.5, 2));               // failed row left out
    assert_eq!(summarise(csv, Some("zscore"), None).unwrap().len(), 1);
    assert!(summarise(csv, None, Some("nope")).unwrap().is_empty());
    assert!(summarise("a,b\n1,2\n", None, None).is_err());
}

#[test]
fn help_overview_lists_every_subcommand_once() {
    let ui = Ui::plain();
    let text = overview(&ui);
    let grouped: Vec<&str> = GROUPS.iter().flat_map(|(_, n)| n.iter().copied()).collect();
    for sc in Cli::command().get_subcommands() {
        let name = sc.get_name();
        assert!(grouped.contains(&name), "{name} is missing from GROUPS");
        assert!(text.contains(&format!("  {name} ")), "{name} is missing from the overview");
    }
    for g in grouped {
        assert!(Cli::command().find_subcommand(g).is_some(), "{g} in GROUPS is not a command");
    }
    for needle in ["GLOBAL OPTIONS", "EXAMPLES", "EXIT CODES", "--no-anim", "--plain", "--json", "--yes"] {
        assert!(text.contains(needle), "{needle}");
    }
}

#[test]
fn run_help_lists_the_documented_flags() {
    let cmd = Cli::command();
    let run = cmd.find_subcommand("run").unwrap();
    let longs: Vec<String> = run.get_arguments().filter_map(|a| a.get_long().map(String::from)).collect();
    for f in ["dataset", "detector", "mode", "threads", "ranks", "window", "stride"] {
        assert!(longs.contains(&f.to_string()), "run has no --{f}");
    }
}

#[test]
fn formatting_helpers() {
    assert_eq!(thousands(5_000_000), "5,000,000");
    assert_eq!(thousands(999), "999");
    let ui = Ui::plain();
    let v = serde_json::json!({"mode":"OMP-4","speedup":3.54,"efficiency":88.0,"elapsedMs":2740.0,"f1":0.91,"identical":true});
    let s = summary_line(&ui, &v);
    assert!(s.contains("OMP-4") && s.contains("3.5x vs C-1") && s.contains("efficiency 88%") && s.contains("2.74 s") && s.contains("F1 0.91") && s.contains("identical ok"), "{s}");
}

#[test]
fn only_our_own_children_can_be_signalled() {
    assert!(!is_safe_pid(0));
    assert!(!is_safe_pid(1));
    assert!(!is_safe_pid(u32::MAX));          // would become -1 as i32
    assert!(is_safe_pid(4242));
}

#[test]
fn no_process_matching_calls_exist_in_the_source() {
    for f in ["runner.rs", "run_cmd.rs", "race_cmd.rs", "serve_cmd.rs", "bench_cmd.rs", "build_cmd.rs", "test_cmd.rs", "main.rs"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(f);
        let text = std::fs::read_to_string(&path).unwrap();
        for line in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
            for bad in ["pkill", "pgrep", "killall", "\"-f\""] {
                assert!(!line.contains(bad), "{f}: forbidden call '{bad}': {line}");
            }
        }
    }
}
