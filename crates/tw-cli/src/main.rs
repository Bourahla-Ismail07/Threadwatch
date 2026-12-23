use std::process::ExitCode;

use tw_cli::{app, runner};

fn main() -> ExitCode {
    runner::install_ctrlc();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = app::run_args(&args, false);
    ExitCode::from(code as u8)
}
