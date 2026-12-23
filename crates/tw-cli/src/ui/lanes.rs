//! Watching a run: one loop reads the child's lines and `progress.bin` at 10 Hz and hands snapshots to a viewer
//! (live terminal view, plain lines, or a race bar). The loop only reads; it never writes to anything a run uses.
use std::collections::VecDeque;
use std::path::Path;
use std::time::{Duration, Instant};

use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph};
use serde_json::Value;

use super::{bold_seg, fmt_rate, gbar_segs, grad, plain_seg, row_width, seg, Seg, Ui, MUTED, TRACK};
use crate::modes::{slot_blocks, Mode};
use crate::progress::{read_meta, Meta, Progress};
use crate::runner::{interrupted, Kind, Running};

pub struct Snapshot<'a> {
    pub meta: Option<&'a Meta>,
    pub done: &'a [i64],
    pub elapsed: Duration,
}

pub trait Viewer {
    fn tick(&mut self, s: &Snapshot);
    /// Sleep up to `d`; returns true when the user asked to stop.
    fn wait(&mut self, d: Duration) -> bool {
        std::thread::sleep(d);
        false
    }
    fn end(&mut self) {}
}

pub struct Outcome {
    pub result: Option<Value>,
    pub code: i32,
    pub cancelled: bool,
    pub stderr_tail: Vec<String>,
}

fn absorb(run: &mut Running, result: &mut Option<Value>, tail: &mut VecDeque<String>) {
    while let Ok(line) = run.rx.try_recv() {
        match line.kind {
            Kind::Out => {
                if let Ok(v) = serde_json::from_str::<Value>(line.text.trim())
                    && v.get("status").is_some() {
                        *result = Some(v);
                    }
            }
            Kind::Err => {
                tail.push_back(line.text);
                if tail.len() > 20 {
                    tail.pop_front();
                }
            }
        }
    }
}

pub fn watch(run: &mut Running, dir: &Path, viewer: &mut dyn Viewer) -> Outcome {
    let start = Instant::now();
    let (mut result, mut tail) = (None, VecDeque::new());
    let (mut meta, mut prog): (Option<Meta>, Option<Progress>) = (None, None);
    let mut cancelled = false;
    loop {
        absorb(run, &mut result, &mut tail);
        if prog.is_none() {
            if meta.is_none() {
                meta = read_meta(&dir.join("meta.json"));
            }
            if meta.is_some() {
                prog = Progress::open(&dir.join("progress.bin")).ok();
            }
        }
        let done = prog.as_ref().map(Progress::all).unwrap_or_default();
        viewer.tick(&Snapshot { meta: meta.as_ref(), done: &done, elapsed: start.elapsed() });
        if interrupted() {
            run.kill();
            cancelled = true;
            break;
        }
        if !run.alive() {
            break;
        }
        if viewer.wait(Duration::from_millis(100)) {
            run.kill();
            cancelled = true;
            break;
        }
    }
    // the runner is gone: late lines, then a last snapshot with the final counters
    std::thread::sleep(Duration::from_millis(30));
    absorb(run, &mut result, &mut tail);
    if let Some(p) = &prog {
        let done = p.all();
        viewer.tick(&Snapshot { meta: meta.as_ref(), done: &done, elapsed: start.elapsed() });
    }
    viewer.end();
    let code = if cancelled { 130 } else { run.wait_code() };
    Outcome { result, code, cancelled, stderr_tail: tail.into_iter().collect() }
}

// ---------------------------------------------------------------- plain lines
pub struct PlainViewer<'a> {
    pub ui: &'a Ui,
    pub label: String,
    last: Instant,
    last_total: i64,
}

impl<'a> PlainViewer<'a> {
    pub fn new(ui: &'a Ui, label: &str) -> Self {
        PlainViewer { ui, label: label.to_string(), last: Instant::now(), last_total: 0 }
    }
}

impl Viewer for PlainViewer<'_> {
    fn tick(&mut self, s: &Snapshot) {
        let Some(meta) = s.meta else { return };
        if self.ui.quiet || self.ui.json || self.last.elapsed() < Duration::from_secs(1) {
            return;
        }
        let total: i64 = s.done.iter().sum();
        let rate = (total - self.last_total) as f64 / self.last.elapsed().as_secs_f64();
        self.last = Instant::now();
        self.last_total = total;
        println!("{} {:>5.1}% {}", self.label, 100.0 * total as f64 / meta.windows.max(1) as f64, fmt_rate(rate));
    }
}

// ---------------------------------------------------------------- race: one bar per mode
pub struct BarViewer {
    pub bar: indicatif::ProgressBar,
}

impl Viewer for BarViewer {
    fn tick(&mut self, s: &Snapshot) {
        if let Some(meta) = s.meta {
            self.bar.set_length(meta.windows.max(1));
            self.bar.set_position(s.done.iter().sum::<i64>().max(0) as u64);
        }
    }
}

// ---------------------------------------------------------------- full-screen live view
pub struct Header {
    pub mode: Mode,
    pub dataset: String,
    pub detector: String,
    pub waiting_note: String,
}

pub struct LiveView<'a> {
    ui: &'a Ui,
    term: DefaultTerminal,
    head: Header,
    spark: Vec<u64>,
    last: Instant,
    last_total: i64,
    sys: Option<sysinfo::System>,
    cpu: Vec<u64>,
    cpu_at: Instant,
}

impl<'a> LiveView<'a> {
    pub fn start(ui: &'a Ui, head: Header) -> LiveView<'a> {
        let term = ratatui::init();
        let mut sys = sysinfo::System::new().ok();
        if let Some(s) = sys.as_mut() {
            s.refresh_cpu_usage();
        }
        LiveView { ui, term, head, spark: Vec::new(), last: Instant::now(), last_total: 0, sys, cpu: Vec::new(), cpu_at: Instant::now() }
    }
}

impl Drop for LiveView<'_> {
    fn drop(&mut self) {
        ratatui::restore();
    }
}

fn rgb(c: (u8, u8, u8)) -> Color {
    Color::Rgb(c.0, c.1, c.2)
}

/// A row of styled segments as one ratatui line.
fn line(row: &[Seg]) -> Line<'static> {
    Line::from(row.iter().map(|s| {
        let mut st = Style::default();
        if let Some(c) = s.fg {
            st = st.fg(rgb(c));
        }
        if s.bold {
            st = st.add_modifier(Modifier::BOLD);
        }
        Span::styled(s.text.clone(), st)
    }).collect::<Vec<_>>())
}

/// A rounded box with a bold title (plain corners without UTF-8).
fn panel(ui: &Ui, title: &str, border: (u8, u8, u8)) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .padding(Padding::horizontal(1))
        .border_type(if ui.utf8 { BorderType::Rounded } else { BorderType::Plain })
        .border_style(Style::default().fg(rgb(border)))
        .title(Span::styled(format!(" {title} "), Style::default().add_modifier(Modifier::BOLD)))
}

fn mil(n: f64) -> String {
    format!("{:.2}M", n / 1e6)
}

impl Viewer for LiveView<'_> {
    fn tick(&mut self, s: &Snapshot) {
        let total: i64 = s.done.iter().sum();
        let dt = self.last.elapsed().as_secs_f64();
        if dt >= 0.1 {
            let rate = ((total - self.last_total).max(0) as f64 / dt) as u64;
            self.spark.push(rate);
            if self.spark.len() > 120 {
                self.spark.remove(0);
            }
            self.last = Instant::now();
            self.last_total = total;
        }
        if self.cpu_at.elapsed() >= Duration::from_millis(500) {
            if let Some(sys) = self.sys.as_mut() {
                sys.refresh_cpu_usage();
                self.cpu = sys.cpus().iter().map(|c| c.usage().round() as u64).collect();
            }
            self.cpu_at = Instant::now();
        }
        let ui = self.ui;
        let head = &self.head;
        let spark = &self.spark;
        let cpu = &self.cpu;
        let blocks: Vec<u64> = match s.meta {
            Some(m) => slot_blocks(m.windows, m.ranks, m.threads, m.slots),
            None => vec![],
        };
        let rate_now = spark.iter().rev().take(5).sum::<u64>() as f64 / spark.iter().rev().take(5).count().max(1) as f64;
        let utf8 = ui.utf8;
        let _ = self.term.draw(|f| {
            let area = f.area();
            let nth = blocks.len();
            let shown = nth.min(14);
            let lane_rows = shown + usize::from(nth > shown);
            let mid_h = (lane_rows.max(4) + 2) as u16;
            let core_cols = ((area.width.saturating_sub(4)) / 16).clamp(1, 4) as usize;
            let core_rows = cpu.len().div_ceil(core_cols).clamp(1, 6);
            let rows = Layout::vertical([Constraint::Length(4), Constraint::Length(mid_h), Constraint::Length(core_rows as u16 + 2), Constraint::Length(1), Constraint::Min(0)]).split(area);
            let mode_col = head.mode.colour();

            // header: marker, mode, dataset, elapsed, then the gradient bar
            let hb = panel(ui, &format!("{} live run", head.mode), mode_col);
            let w = hb.inner(rows[0]).width as usize;
            let elapsed = format!("{:.1} s", s.elapsed.as_secs_f64());
            let mut r1 = vec![seg(format!("{} ", head.mode.marker(utf8)), Some(mode_col)), bold_seg(head.mode.to_string()),
                seg(format!("  {} {} {}", head.dataset, ui.dot(), head.detector), Some(MUTED))];
            r1.push(plain_seg(" ".repeat(w.saturating_sub(row_width(&r1) + elapsed.len() + 1))));
            r1.push(seg(elapsed, Some(MUTED)));
            let windows = s.meta.map(|m| m.windows).unwrap_or(0);
            let r2 = match s.meta {
                Some(_) => {
                    let frac = total.max(0) as f64 / windows.max(1) as f64;
                    let tail = format!("{} / {}", mil(total.max(0) as f64), mil(windows as f64));
                    let mut r = gbar_segs(ui, frac, w.saturating_sub(7 + tail.len() + 1).clamp(8, 60), None);
                    r.push(plain_seg(format!(" {:>3.0}%  ", frac * 100.0)));
                    r.push(seg(tail, Some(MUTED)));
                    r
                }
                None => vec![seg(head.waiting_note.clone(), Some(MUTED))],
            };
            f.render_widget(Paragraph::new(vec![line(&r1), line(&r2)]).block(hb), rows[0]);

            // threads (left) and throughput (right)
            let mid = Layout::horizontal([Constraint::Percentage(46), Constraint::Percentage(54)]).split(rows[1]);
            let tb = panel(ui, "Threads", MUTED);
            let tw = tb.inner(mid[0]).width as usize;
            let mut lanes: Vec<Line> = Vec::new();
            for (i, blk) in blocks.iter().enumerate().take(shown) {
                let d = s.done.get(i).copied().unwrap_or(0).max(0) as f64;
                let ratio = if *blk > 0 { (d / *blk as f64).clamp(0.0, 1.0) } else { 1.0 };
                let mut r = vec![seg(format!("T{i:<2}"), Some(MUTED)), plain_seg(" ")];
                r.extend(gbar_segs(ui, ratio, tw.saturating_sub(3 + 1 + 1 + 7).max(4), None));
                r.push(seg(format!(" {:>6}", mil(d)), Some(MUTED)));
                lanes.push(line(&r));
            }
            if nth > shown {
                lanes.push(line(&[seg(format!("+{} more", nth - shown), Some(MUTED))]));
            }
            f.render_widget(Paragraph::new(lanes).block(tb), mid[0]);

            let rb = panel(ui, "Throughput", MUTED);
            let cols = rb.inner(mid[1]).width as usize;
            let top = spark.iter().copied().max().unwrap_or(0).max(1) as f64;
            let vals: Vec<f64> = std::iter::repeat_n(0.0, cols.saturating_sub(spark.len())).chain(spark.iter().rev().take(cols).rev().map(|v| *v as f64 / top)).collect();
            let glyphs: Vec<char> = if utf8 { " ▁▂▃▄▅▆▇█".chars().collect() } else { " .:-=+*#@".chars().collect() };
            let mut chart: Vec<Line> = (0..3).map(|r| {
                let cells: Vec<Seg> = vals.iter().enumerate().map(|(i, v)| {
                    let level = ((v * 24.0).round() as i64 - (2 - r as i64) * 8).clamp(0, 8) as usize;
                    seg(glyphs[level].to_string(), Some(grad(i as f64 / cols.max(2) as f64)))
                }).collect();
                line(&cells)
            }).collect();
            chart.push(line(&[bold_seg(fmt_rate(rate_now))]));
            f.render_widget(Paragraph::new(chart).block(rb), mid[1]);

            // cores
            let cb = panel(ui, &format!("Cores ({} logical)", cpu.len()), MUTED);
            let mut grid: Vec<Line> = Vec::new();
            for chunk in cpu.chunks(core_cols).take(core_rows) {
                let mut r: Vec<Seg> = Vec::new();
                for (j, load) in chunk.iter().enumerate() {
                    let i = grid.len() * core_cols + j;
                    let l = *load as f64 / 100.0;
                    r.push(seg(format!("C{i:<2} "), Some(MUTED)));
                    r.extend(gbar_segs(ui, l, 6, (l < 0.10).then_some(TRACK)));
                    r.push(seg(format!(" {:>3}%  ", load), Some(MUTED)));
                }
                grid.push(line(&r));
            }
            f.render_widget(Paragraph::new(grid).block(cb), rows[2]);

            f.render_widget(Paragraph::new(line(&[seg("  q quit   Ctrl-C cancel        reading progress.bin (read-only)", Some(MUTED))])), rows[3]);
        });
    }

    fn wait(&mut self, d: Duration) -> bool {
        if event::poll(d).unwrap_or(false)
            && let Ok(Event::Key(k)) = event::read() {
                let ctrl_c = k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('c');
                return ctrl_c || matches!(k.code, KeyCode::Char('q') | KeyCode::Esc);
            }
        false
    }
}
