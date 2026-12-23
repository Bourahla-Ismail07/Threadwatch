//! Child processes: stream lines without blocking the UI, track the child, kill the whole tree.
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use crate::config::Project;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

pub fn install_ctrlc() {
    let _ = ctrlc::set_handler(|| INTERRUPTED.store(true, Ordering::SeqCst));
}

pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

/// The shell runs many commands in one process: forget a Ctrl-C that already cancelled an earlier one.
pub fn reset_interrupted() {
    INTERRUPTED.store(false, Ordering::SeqCst);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Out,
    Err,
}

#[derive(Debug, Clone)]
pub struct Line {
    pub kind: Kind,
    pub text: String,
}

/// A running child whose whole process tree is killed on drop.
pub struct Running {
    pub child: Child,
    pub rx: Receiver<Line>,
}

impl Running {
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
    pub fn kill(&mut self) {
        kill_tree(&mut self.child);
    }
    pub fn wait_code(&mut self) -> i32 {
        self.child.wait().ok().and_then(|s| s.code()).unwrap_or(1)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            kill_tree(&mut self.child);
        }
    }
}

/// Kill a child that `tw` itself spawned, together with everything it started.
///
/// Safety rules (never relaxed): only a PID returned by our own `spawn` is ever signalled; PIDs 0 and 1 (and anything
/// that does not fit a positive i32) are refused, so `kill(0)` / `kill(-1)` can never reach our own session or the
/// whole machine; no name or command-line matching (`pkill -f`, `pgrep -f`, `killall`) is used anywhere.
/// Windows: `taskkill /PID <pid> /T /F` (the whole tree under that PID).
/// Unix: the child was started with `process_group(0)`, so its group id equals its pid; the group is killed with
/// SIGKILL via `kill -KILL -- -<pgid>`.
pub fn kill_tree(child: &mut Child) {
    let pid = child.id();
    if is_safe_pid(pid) {
        if cfg!(windows) {
            let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        } else {
            let _ = Command::new("kill").args(["-KILL", "--", &format!("-{pid}")]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// A PID we may signal: positive, above 1, and representable as a signed 32-bit number.
pub fn is_safe_pid(pid: u32) -> bool {
    pid > 1 && i32::try_from(pid).is_ok()
}

fn pump<R: std::io::Read + Send + 'static>(stream: R, kind: Kind, tx: Sender<Line>) {
    std::thread::spawn(move || {
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            if tx.send(Line { kind, text: line }).is_err() {
                break;
            }
        }
    });
}

pub fn spawn(cmd: &mut Command) -> anyhow::Result<Running> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().map_err(|e| anyhow::anyhow!("cannot start {:?}: {e}", cmd.get_program()))?;
    let (tx, rx) = mpsc::channel();
    pump(child.stdout.take().unwrap(), Kind::Out, tx.clone());
    pump(child.stderr.take().unwrap(), Kind::Err, tx);
    Ok(Running { child, rx })
}

/// Run to the end, calling `on_line` for every line. Returns the exit code (130 on Ctrl-C).
pub fn run_streaming(cmd: &mut Command, mut on_line: impl FnMut(&Line)) -> anyhow::Result<i32> {
    let mut run = spawn(cmd)?;
    loop {
        if interrupted() {
            run.kill();
            return Ok(130);
        }
        match run.rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => on_line(&line),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    while let Ok(line) = run.rx.try_recv() {
        on_line(&line);
    }
    Ok(run.wait_code())
}

/// Python command with the project on the path and unbuffered output.
pub fn python(project: &Project, args: &[&str]) -> anyhow::Result<Command> {
    let py = project.python().ok_or_else(|| anyhow::anyhow!("python not found (activate the venv or set `python` in tw.toml)"))?;
    let mut c = Command::new(py);
    c.args(args).current_dir(&project.root).env("PYTHONUNBUFFERED", "1").env("PYTHONPATH", project.root.join("python"));
    Ok(c)
}

/// `make <target>`; on Windows through the MSYS2 UCRT64 shell when it is installed.
pub fn make(project: &Project, target: &str) -> anyhow::Result<Command> {
    if let Some(root) = project.msys2() {
        let mut c = Command::new(root.join("usr").join("bin").join("bash.exe"));
        c.args(["-lc", &format!("make {target}")]).env("MSYSTEM", "UCRT64").env("CHERE_INVOKING", "1").current_dir(&project.root);
        return Ok(c);
    }
    let exe = project.cfg.make.clone().map(Into::into).or_else(|| which::which("make").ok().or_else(|| which::which("mingw32-make").ok()));
    let exe = exe.ok_or_else(|| anyhow::anyhow!("make not found (set `make` or `msys2_root` in tw.toml)"))?;
    let mut c = Command::new(exe);
    c.arg(target).current_dir(&project.root);
    Ok(c)
}

/// Quick capture (stdout+stderr joined) with exit code; used by `doctor` and `version`.
pub fn capture(cmd: &mut Command) -> (i32, String) {
    match cmd.stdin(Stdio::null()).output() {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).to_string();
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            (o.status.code().unwrap_or(1), s.trim().to_string())
        }
        Err(e) => (127, e.to_string()),
    }
}
