//! Terminal look: brand colours, markers, number formats. Animation is off for pipes, NO_COLOR,
//! TW_REDUCED_MOTION=1, --no-anim, --plain, --json and -q.
pub mod banner;
pub mod lanes;
pub mod spinner;

use std::io::IsTerminal;

use serde_json::Value;

pub const ALERT: (u8, u8, u8) = (0xF8, 0x71, 0x71);
pub const OK: (u8, u8, u8) = (0x4A, 0xDE, 0x80);
pub const MUTED: (u8, u8, u8) = (0x9A, 0xA6, 0xB2);
pub const ACCENT: (u8, u8, u8) = (0x2D, 0xD4, 0xBF);
pub const BLUE: (u8, u8, u8) = (0x60, 0xA5, 0xFA);
/// Empty part of a bar.
pub const TRACK: (u8, u8, u8) = (0x3A, 0x45, 0x58);

/// The Panel gradient: teal to blue, `f` in 0..=1.
pub fn grad(f: f64) -> (u8, u8, u8) {
    let f = f.clamp(0.0, 1.0);
    let mix = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * f).round() as u8;
    (mix(ACCENT.0, BLUE.0), mix(ACCENT.1, BLUE.1), mix(ACCENT.2, BLUE.2))
}

/// Display width in terminal cells (so colour codes and wide glyphs do not break alignment).
pub fn text_width(s: &str) -> usize {
    unicode_width::UnicodeWidthStr::width(s)
}

/// Pad plain text on the right to `w` cells. Pad first, colour afterwards.
pub fn pad_end(s: &str, w: usize) -> String {
    format!("{s}{}", " ".repeat(w.saturating_sub(text_width(s))))
}

/// Pad plain text on the left to `w` cells.
pub fn pad_start(s: &str, w: usize) -> String {
    format!("{}{s}", " ".repeat(w.saturating_sub(text_width(s))))
}

/// A piece of styled text. Rows of segments are measured and clipped by cells, then rendered once.
#[derive(Debug, Clone)]
pub struct Seg {
    pub text: String,
    pub fg: Option<(u8, u8, u8)>,
    pub bold: bool,
}

pub fn seg(text: impl Into<String>, fg: Option<(u8, u8, u8)>) -> Seg {
    Seg { text: text.into(), fg, bold: false }
}

pub fn bold_seg(text: impl Into<String>) -> Seg {
    Seg { text: text.into(), fg: None, bold: true }
}

pub fn plain_seg(text: impl Into<String>) -> Seg {
    Seg { text: text.into(), fg: None, bold: false }
}

pub fn row_width(row: &[Seg]) -> usize {
    row.iter().map(|s| text_width(&s.text)).sum()
}

/// First `n` cells of a row (the banner reveal).
pub fn clip_row(row: &[Seg], n: usize) -> Vec<Seg> {
    let (mut out, mut left) = (Vec::new(), n);
    for s in row {
        if left == 0 {
            break;
        }
        let mut t = String::new();
        for ch in s.text.chars() {
            let w = text_width(ch.encode_utf8(&mut [0u8; 4]));
            if w > left {
                left = 0;
                break;
            }
            t.push(ch);
            left -= w;
        }
        out.push(Seg { text: t, ..s.clone() });
    }
    out
}

/// A gradient bar as segments: `█` filled with the gradient, `░` empty (ASCII: `#` and `-`).
pub fn gbar_segs(ui: &Ui, f: f64, w: usize, colour: Option<(u8, u8, u8)>) -> Vec<Seg> {
    let f = if f.is_finite() { f.clamp(0.0, 1.0) } else { 0.0 };
    let filled = (f * w as f64).round() as usize;
    let (on, off) = if ui.utf8 { ("█", "░") } else { ("#", "-") };
    let mut v: Vec<Seg> = (0..filled.min(w)).map(|i| seg(on, Some(colour.unwrap_or_else(|| grad(i as f64 / (w.max(2) - 1) as f64))))).collect();
    if filled < w {
        v.push(seg(off.repeat(w - filled), Some(TRACK)));
    }
    v
}

impl Ui {
    pub fn render_row(&self, row: &[Seg]) -> String {
        row.iter().map(|s| {
            let t = match s.fg { Some(c) => self.paint(c, &s.text), None => s.text.clone() };
            if s.bold { self.bold(&t) } else { t }
        }).collect()
    }
}

/// A rounded box (ASCII corners without UTF-8) around `rows`, `width` cells wide, with a title in the top edge.
pub fn boxed(ui: &Ui, title: &str, rows: Vec<Vec<Seg>>, width: usize, border: Option<(u8, u8, u8)>) -> Vec<Vec<Seg>> {
    let (tl, tr, bl, br, h, v) = if ui.utf8 { ("╭", "╮", "╰", "╯", "─", "│") } else { ("+", "+", "+", "+", "-", "|") };
    let b = |t: &str| seg(t, border.or(Some(MUTED)));
    let inner = width.saturating_sub(4);
    let mut out = Vec::new();
    let mut top = vec![b(tl)];
    if title.is_empty() {
        top.push(b(&h.repeat(width.saturating_sub(2))));
    } else {
        let t = format!(" {title} ");
        let used = 1 + text_width(&t);
        top.push(b(h));
        top.push(Seg { text: t, fg: None, bold: true });
        top.push(b(&h.repeat(width.saturating_sub(used + 2))));
    }
    top.push(b(tr));
    out.push(top);
    for r in rows {
        let pad = inner.saturating_sub(row_width(&r));
        let mut line = vec![b(v), plain_seg(" ")];
        line.extend(r);
        line.push(plain_seg(" ".repeat(pad + 1)));
        line.push(b(v));
        out.push(line);
    }
    out.push(vec![b(bl), b(&h.repeat(width.saturating_sub(2))), b(br)]);
    out
}

#[derive(Debug, Clone)]
pub struct Ui {
    pub color: bool,
    pub anim: bool,
    pub utf8: bool,
    pub json: bool,
    pub quiet: bool,
    pub yes: bool,
    /// stdin and stdout are terminals (full-screen views need both); `interactive` also needs no --yes / --json.
    pub tty: bool,
    pub interactive: bool,
}

impl Ui {
    pub fn detect(no_anim: bool, plain: bool, json: bool, yes: bool, quiet: bool) -> Ui {
        let out_tty = std::io::stdout().is_terminal();
        let in_tty = std::io::stdin().is_terminal();
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        let color = out_tty && !plain && !no_color && !json;
        let reduced = std::env::var("TW_REDUCED_MOTION").is_ok_and(|v| v == "1");
        let anim = out_tty && !no_anim && !plain && !reduced && !json && !quiet && !no_color;
        let ascii = std::env::var("TW_ASCII").is_ok_and(|v| v == "1");
        let utf8 = !plain && !ascii && (cfg!(windows) || ["LC_ALL", "LC_CTYPE", "LANG"].iter().any(|k| {
            std::env::var(k).is_ok_and(|v| v.to_lowercase().replace('-', "").contains("utf8"))
        }));
        Ui { color, anim, utf8, json, quiet, yes, tty: in_tty && out_tty, interactive: in_tty && out_tty && !yes && !json }
    }

    /// For tests and library callers: everything off.
    pub fn plain() -> Ui {
        Ui { color: false, anim: false, utf8: false, json: false, quiet: false, yes: true, tty: false, interactive: false }
    }

    pub fn paint(&self, c: (u8, u8, u8), s: &str) -> String {
        if self.color { format!("\x1b[38;2;{};{};{}m{s}\x1b[0m", c.0, c.1, c.2) } else { s.to_string() }
    }
    pub fn bold(&self, s: &str) -> String {
        if self.color { format!("\x1b[1m{s}\x1b[0m") } else { s.to_string() }
    }
    pub fn dim(&self, s: &str) -> String {
        self.paint(MUTED, s)
    }
    pub fn tick(&self) -> String {
        self.paint(OK, if self.utf8 { "✔" } else { "ok" })
    }
    pub fn cross(&self) -> String {
        self.paint(ALERT, if self.utf8 { "✗" } else { "FAIL" })
    }
    pub fn warn(&self) -> String {
        self.paint((0xFB, 0xBF, 0x24), if self.utf8 { "!" } else { "warn" })
    }
    pub fn dot(&self) -> &'static str {
        if self.utf8 { "·" } else { "-" }
    }
    pub fn error(&self, msg: &str) {
        eprintln!("{} {msg}", self.paint(ALERT, "error:"));
    }
    pub fn info(&self, msg: &str) {
        if !self.quiet {
            println!("{msg}");
        }
    }
}

pub fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn fmt_seconds(ms: f64) -> String {
    if ms >= 60_000.0 { format!("{:.1} min", ms / 60_000.0) } else if ms >= 1000.0 { format!("{:.2} s", ms / 1000.0) } else { format!("{ms:.1} ms") }
}

pub fn fmt_rate(per_s: f64) -> String {
    if per_s >= 1e6 { format!("{:.2} M win/s", per_s / 1e6) } else { format!("{:.0} k win/s", per_s / 1e3) }
}

/// `OMP-4 · 3.5x vs C-1 · efficiency 88% · 2.74 s · F1 0.91 · identical ✓` from a runner result line.
pub fn summary_line(ui: &Ui, r: &Value) -> String {
    let mode = crate::modes::Mode::parse(r["mode"].as_str().unwrap_or("c1"), 1, 2).ok();
    let label = r["mode"].as_str().unwrap_or("?").to_string();
    let head = match &mode {
        Some(m) => ui.paint(m.colour(), &format!("{} {}", m.marker(ui.utf8), label)),
        None => label,
    };
    let sep = format!(" {} ", ui.dot());
    let mut parts = vec![head];
    if let Some(sp) = r["speedup"].as_f64() {
        parts.push(format!("{sp:.1}x vs C-1"));
    }
    if let Some(e) = r["efficiency"].as_f64() {
        parts.push(format!("efficiency {e:.0}%"));
    }
    if let Some(ms) = r["elapsedMs"].as_f64() {
        parts.push(fmt_seconds(ms));
    }
    if let Some(f1) = r["f1"].as_f64() {
        parts.push(format!("F1 {f1:.2}"));
    }
    match r["identical"].as_bool() {
        Some(true) => parts.push(format!("identical {}", ui.tick())),
        Some(false) => parts.push(format!("identical {}", ui.cross())),
        None => {}
    }
    parts.join(&sep)
}
