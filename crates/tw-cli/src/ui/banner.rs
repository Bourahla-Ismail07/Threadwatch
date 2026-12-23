//! The start banner (Panel style): a rounded box, five gradient strands joining into a dot, the name and the tagline.
//! The box is revealed from left to right in 0.6 s when animation is on; otherwise it is printed at once.
use std::io::Write;
use std::time::Duration;

use super::{boxed, clip_row, grad, pad_end, row_width, seg, bold_seg, plain_seg, Seg, Ui, ACCENT, ALERT, MUTED};

const WIDTH: usize = 50;

fn rows(ui: &Ui) -> Vec<Vec<Seg>> {
    let inner = WIDTH - 4;
    let (strand, dot) = if ui.utf8 { ("▰", "●") } else { ("=", "o") };
    let mut r1: Vec<Seg> = (0..5).map(|i| seg(strand, Some(grad(i as f64 / 4.0)))).collect();
    r1.push(seg(dot, Some(ALERT)));
    r1.push(bold_seg(" THREADWATCH"));
    let version = format!("v{}", env!("CARGO_PKG_VERSION"));
    let pad = inner.saturating_sub(row_width(&r1) + version.len());
    r1.push(plain_seg(" ".repeat(pad)));
    r1.push(seg(version, Some(MUTED)));
    let r2 = vec![seg(pad_end("Same detections, in a fraction of the time.", inner), Some(MUTED))];
    boxed(ui, "", vec![r1, r2], WIDTH, Some(ACCENT))
}

/// The banner and one hint line under it.
pub fn show(ui: &Ui, hint: &[Seg]) {
    if ui.quiet || ui.json {
        return;
    }
    let full = rows(ui);
    let mut out = std::io::stdout();
    println!();
    if ui.anim && ui.tty {
        let h = full.len();
        for k in (0..=WIDTH).step_by(2) {
            for line in &full {
                let _ = writeln!(out, "{}", ui.render_row(&clip_row(line, k)));
            }
            let _ = out.flush();
            if k < WIDTH {
                let _ = ratatui::crossterm::execute!(out, ratatui::crossterm::cursor::MoveUp(h as u16));
                std::thread::sleep(Duration::from_millis((600 / (WIDTH / 2)) as u64));
            }
        }
    } else {
        for line in &full {
            println!("{}", ui.render_row(line));
        }
    }
    println!();
    println!("{}", ui.render_row(hint));
}
