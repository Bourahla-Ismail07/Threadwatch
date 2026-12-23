//! `tw serve`: start the dashboard service (D-07) and print the URL.
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::cli::ServeArgs;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::runner;
use crate::ui::{spinner, Ui};

pub fn healthy(port: u16) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) else { return false };
    let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
    if s.write_all(b"GET /api/health HTTP/1.0\r\nHost: localhost\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = String::new();
    let _ = s.read_to_string(&mut buf);
    buf.starts_with("HTTP/1.") && buf.contains(" 200 ")
}

pub fn run(ui: &Ui, project: &Project, a: &ServeArgs) -> TwResult<()> {
    let port = a.port.unwrap_or(project.cfg.port);
    if healthy(port) {
        return Err(TwError::Failed(format!("something already answers on port {port}; use --port")));
    }
    let p = port.to_string();
    let mut cmd = runner::python(project, &["-m", "uvicorn", "threadwatch.service.app:app", "--host", "127.0.0.1", "--port", &p, "--log-level", "warning"])?;
    let mut child = runner::spawn(&mut cmd)?;
    let sp = spinner::spinner(ui, "starting the dashboard service", true);
    let start = Instant::now();
    let mut tail: Vec<String> = vec![];
    loop {
        while let Ok(l) = child.rx.try_recv() { tail.push(l.text); if tail.len() > 20 { tail.remove(0); } }
        if healthy(port) { break; }
        if !child.alive() || start.elapsed() > Duration::from_secs(30) || runner::interrupted() {
            sp.finish_and_clear();
            child.kill();
            if runner::interrupted() { return Err(TwError::Cancelled); }
            return Err(TwError::Failed(format!("the service did not start: {}", tail.last().cloned().unwrap_or_else(|| "no output (pip install fastapi uvicorn httpx?)".into()))));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    sp.finish_and_clear();
    let url = format!("http://127.0.0.1:{port}");
    if ui.json { println!("{}", serde_json::json!({"url": url, "port": port})); } else { println!("{} dashboard at {}   (Ctrl-C to stop)", ui.tick(), ui.bold(&url)); }
    while child.alive() && !runner::interrupted() {
        while let Ok(l) = child.rx.try_recv() { if !ui.quiet { eprintln!("{}", l.text); } }
        std::thread::sleep(Duration::from_millis(200));
    }
    child.kill();
    if runner::interrupted() { Ok(()) } else { Err(TwError::Failed("the service stopped".into())) }
}
