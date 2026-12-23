//! `tw`: orchestrates and displays. It starts make, pytest, python and mpiexec as processes and reads files.
//! It never computes a detection.
pub mod app;
pub mod bench_cmd;
pub mod build_cmd;
pub mod cli;
pub mod config;
pub mod doctor;
pub mod error;
pub mod modes;
pub mod progress;
pub mod prompts;
pub mod race_cmd;
pub mod results_cmd;
pub mod run_cmd;
pub mod runner;
pub mod serve_cmd;
pub mod shell_cmd;
pub mod test_cmd;
pub mod ui;
