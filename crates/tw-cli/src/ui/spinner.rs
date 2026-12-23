//! Spinner and progress-bar helpers (indicatif). Hidden when animation is off.
use std::time::Duration;

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

use super::Ui;

pub fn spinner(ui: &Ui, msg: &str, tick: bool) -> ProgressBar {
    let pb = if ui.anim { ProgressBar::new_spinner() } else { ProgressBar::with_draw_target(None, ProgressDrawTarget::hidden()) };
    pb.set_style(ProgressStyle::with_template("{spinner:.cyan} {msg} {elapsed:.dim}").unwrap().tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "));
    pb.set_message(msg.to_string());
    if ui.anim && tick {
        pb.enable_steady_tick(Duration::from_millis(100));
    }
    pb
}

fn bar_style() -> ProgressStyle {
    ProgressStyle::with_template("{msg:<12} [{bar:30.cyan/blue}] {percent:>3}% {elapsed:.dim}").unwrap().progress_chars("█▉▊▋▌▍▎▏ ")
}

pub fn bar(ui: &Ui, len: u64, msg: &str) -> ProgressBar {
    let pb = if ui.anim { ProgressBar::new(len) } else { ProgressBar::with_draw_target(Some(len), ProgressDrawTarget::hidden()) };
    pb.set_style(bar_style());
    pb.set_message(msg.to_string());
    pb
}

/// A bar that belongs to `multi` from its first draw. Setting the style or message on a bar that is not yet
/// attached would draw a stray line that the multi never erases (that left four dead lines in `tw race`).
pub fn bar_in(multi: &MultiProgress, len: u64, msg: &str) -> ProgressBar {
    let pb = multi.add(ProgressBar::new(len));
    pb.set_style(bar_style());
    pb.set_message(msg.to_string());
    pb
}
