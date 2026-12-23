//! Command definitions. The help overview is generated from these same definitions, so it cannot drift.
use clap::builder::styling::{AnsiColor, Styles};
use clap::{Args, CommandFactory, Parser, Subcommand};
use clap_complete::Shell;

use crate::ui::Ui;

const STYLES: Styles = Styles::styled()
    .header(AnsiColor::Cyan.on_default().bold())
    .usage(AnsiColor::Cyan.on_default().bold())
    .literal(AnsiColor::BrightCyan.on_default())
    .placeholder(AnsiColor::BrightBlack.on_default());

const SUB_TEMPLATE: &str = "{about}\n\nUSAGE\n  {usage}\n\nOPTIONS\n{options}\n{after-help}";

#[derive(Parser, Debug)]
#[command(name = "tw", version, about = "Threadwatch CLI", disable_help_subcommand = true,
          disable_version_flag = true, styles = STYLES, subcommand_help_heading = "COMMANDS")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Cmd>,
    #[command(flatten)]
    pub global: Global,
}

#[derive(Args, Debug, Clone, Default)]
pub struct Global {
    /// No animations
    #[arg(long, global = true)]
    pub no_anim: bool,
    /// No colour and no cursor control
    #[arg(long, global = true)]
    pub plain: bool,
    /// Machine-readable output
    #[arg(long, global = true)]
    pub json: bool,
    /// Accept defaults, never prompt
    #[arg(long, short = 'y', global = true)]
    pub yes: bool,
    /// Print only the result
    #[arg(short = 'q', long, global = true)]
    pub quiet: bool,
}

#[derive(Subcommand, Debug)]
pub enum Cmd {
    /// Interactive shell: one prompt, many commands (the default for `tw` on a terminal)
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw shell\n  printf 'version\\nexit\\n' | tw shell\n\nINSIDE THE SHELL\n  run -d syn_5M --detector mad --mode omp -t 4\n  help, help run, menu, clear, exit")]
    Shell,
    /// Check the toolchain: gcc, Python 64-bit, make, MPI, the DLL
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw doctor\n  tw doctor --json\n\nMENU\n  main menu > Doctor")]
    Doctor,
    /// Build threadwatch.dll with make
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw build\n  tw build --plain\n\nMENU\n  main menu > Build")]
    Build,
    /// Run the SDK, Python and MPI tests
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw test --all\n  tw test --sdk --py\n\nMENU\n  main menu > Test (multi-select: SDK, Python, MPI)")]
    Test(TestArgs),
    /// One detection run with a live view
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw run -d syn_5M --detector mad --mode omp -t 4\n  tw run -d syn_5M --detector kmeans --mode hyb --ranks 2 -t 2 --yes\n\nMENU\n  dataset > detector > mode > threads (> ranks > input) > window > stride > confirm")]
    Run(RunArgs),
    /// Several modes one after another on the same data
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw race -d syn_5M --detector mad --modes c1,omp4,mpi4,hyb2x2\n  tw race -d syn_1M --detector zscore --modes c1,omp2,omp4 --yes\n\nMENU\n  dataset > detector > modes (multi-select)")]
    Race(RaceArgs),
    /// The full benchmark campaign (quiet while timing)
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw bench --resume --quiet\n  tw bench -- --sizes 1M,2M\n\nMENU\n  main menu > Bench   (arguments after -- go to experiments/run_matrix.py)")]
    Bench(BenchArgs),
    /// Print summary tables from results.csv
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw results\n  tw results --detector mad -d syn_5M\n\nMENU\n  main menu > Results")]
    Results(ResultsArgs),
    /// Start the web dashboard
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw serve\n  tw serve --port 8100\n\nMENU\n  main menu > Serve")]
    Serve(ServeArgs),
    /// Show CLI, DLL and package versions
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw version\n  tw version --deep")]
    Version(VersionArgs),
    /// This screen, or help for one command
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw help\n  tw help run")]
    Help {
        /// Command to describe
        command: Vec<String>,
    },
    /// Print shell completions
    #[command(help_template = SUB_TEMPLATE, after_help = "EXAMPLES\n  tw completions powershell\n  tw completions bash")]
    Completions {
        /// powershell, bash, zsh or fish
        shell: Shell,
    },
}

#[derive(Args, Debug, Clone, Default)]
pub struct TestArgs {
    /// SDK tests (C kernels, determinism, progress counters)
    #[arg(long)]
    pub sdk: bool,
    /// Python tests (data, detectors, metrics, service, runner)
    #[arg(long)]
    pub py: bool,
    /// MPI tests under mpiexec (2 and 4 ranks)
    #[arg(long)]
    pub mpi: bool,
    /// Everything
    #[arg(long)]
    pub all: bool,
}

#[derive(Args, Debug, Clone, Default)]
pub struct RunArgs {
    /// Series name, e.g. syn_5M [menu: every series in data/series]
    #[arg(short = 'd', long)]
    pub dataset: Option<String>,
    /// zscore, mad, kmeans or iforest
    #[arg(long, value_parser = ["zscore", "mad", "kmeans", "iforest"])]
    pub detector: Option<String>,
    /// py-seq, c1, omp, mpi, hyb (or a token such as omp4, mpi4, hyb2x2)
    #[arg(long)]
    pub mode: Option<String>,
    /// OpenMP threads per rank
    #[arg(short = 't', long)]
    pub threads: Option<u32>,
    /// MPI ranks (mpi, hyb)
    #[arg(long)]
    pub ranks: Option<u32>,
    /// MPI input mode: file or scatter
    #[arg(long, value_parser = ["file", "scatter"])]
    pub input: Option<String>,
    /// Window length w (default 256)
    #[arg(short = 'w', long)]
    pub window: Option<u32>,
    /// Stride s (default 1)
    #[arg(short = 's', long)]
    pub stride: Option<u32>,
    /// Skip the C-1 reference run (no speed-up or identical check)
    #[arg(long)]
    pub no_ref: bool,
    /// Allow more threads or ranks than logical cores
    #[arg(long)]
    pub allow_oversubscribe: bool,
}

#[derive(Args, Debug, Clone, Default)]
pub struct RaceArgs {
    /// Series name
    #[arg(short = 'd', long)]
    pub dataset: Option<String>,
    /// zscore, mad, kmeans or iforest
    #[arg(long, value_parser = ["zscore", "mad", "kmeans", "iforest"])]
    pub detector: Option<String>,
    /// Comma list: c1,omp2,omp4,mpi4,hyb2x2
    #[arg(long)]
    pub modes: Option<String>,
    /// Window length w (default 256)
    #[arg(short = 'w', long)]
    pub window: Option<u32>,
    /// Stride s (default 1)
    #[arg(short = 's', long)]
    pub stride: Option<u32>,
    /// Allow more threads or ranks than logical cores
    #[arg(long)]
    pub allow_oversubscribe: bool,
}

#[derive(Args, Debug, Clone, Default)]
pub struct BenchArgs {
    /// Skip cells already in results.csv
    #[arg(long)]
    pub resume: bool,
    /// Arguments passed to experiments/run_matrix.py
    #[arg(last = true)]
    pub extra: Vec<String>,
}

#[derive(Args, Debug, Clone, Default)]
pub struct ResultsArgs {
    /// Only this detector
    #[arg(long)]
    pub detector: Option<String>,
    /// Only this series
    #[arg(short = 'd', long)]
    pub dataset: Option<String>,
}

#[derive(Args, Debug, Clone, Default)]
pub struct ServeArgs {
    /// Port (default 8000, or `port` in tw.toml)
    #[arg(long)]
    pub port: Option<u16>,
}

#[derive(Args, Debug, Clone, Default)]
pub struct VersionArgs {
    /// Also load the DLL through Python and read its version (slower)
    #[arg(long)]
    pub deep: bool,
}

/// Command groups of the overview; every subcommand must be listed in one (a test checks it).
pub const GROUPS: [(&str, &[&str]); 5] = [
    ("START", &["shell"]),
    ("SETUP", &["doctor", "build"]),
    ("VERIFY", &["test"]),
    ("RUN", &["run", "race", "bench"]),
    ("INSPECT", &["results", "serve", "version", "help", "completions"]),
];

/// The grouped overview, built from the clap definitions.
pub fn overview(ui: &Ui) -> String {
    let cmd = Cli::command();
    let mut s = format!("{}  (tw {})\n{}\n\n", ui.bold("Threadwatch CLI"), env!("CARGO_PKG_VERSION"), ui.dim("Same detections, in a fraction of the time."));
    s.push_str(&format!("{}\n  tw <command> [options]        run with no command to open the shell\n\n", ui.paint(crate::ui::ACCENT, "USAGE")));
    for (group, names) in GROUPS {
        s.push_str(&format!("{}\n", ui.paint(crate::ui::ACCENT, group)));
        for n in names {
            if let Some(sc) = cmd.find_subcommand(n) {
                let about = sc.get_about().map(|a| a.to_string()).unwrap_or_default();
                s.push_str(&format!("  {} {}\n", ui.bold(&format!("{n:<13}")), about));
            }
        }
        s.push('\n');
    }
    s.push_str(&format!("{}\n  --no-anim     No animations\n  --plain       No colour and no cursor control\n  --json        Machine-readable output\n  --yes         Accept defaults, never prompt\n  -q, --quiet   Print only the result\n  -h, --help    Help\n\n", ui.paint(crate::ui::ACCENT, "GLOBAL OPTIONS")));
    s.push_str(&format!("{}\n  tw run -d syn_5M --detector mad --mode omp -t 4\n  tw race -d syn_5M --detector mad --modes c1,omp4,mpi4,hyb2x2\n  tw bench --resume --quiet\n  tw test --sdk --py\n\n", ui.paint(crate::ui::ACCENT, "EXAMPLES")));
    s.push_str(&format!("{}\n  0 success   1 a step failed   2 usage error or missing flags   130 cancelled\n\n", ui.paint(crate::ui::ACCENT, "EXIT CODES")));
    s.push_str(&format!("{}\n  NO_COLOR            no colour\n  TW_REDUCED_MOTION=1 no animation\n  Config file         tw.toml in the project folder; last choices in ~/.config/tw/last.json\n", ui.paint(crate::ui::ACCENT, "ENVIRONMENT")));
    s
}
