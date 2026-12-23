//! `tw doctor` and `tw version`.
use std::process::Command;
use std::time::Duration;

use serde_json::{json, Value};

use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::runner;
use crate::ui::Ui;

pub struct Check {
    pub name: String,
    pub ok: bool,
    pub required: bool,
    pub detail: String,
    pub hint: String,
}

const PROBE: &str = r#"
import json, struct, sys, importlib
out = {"bits": struct.calcsize("P") * 8, "version": sys.version.split()[0]}
for m in ("numpy", "sklearn", "mpi4py", "fastapi", "uvicorn", "pydantic", "httpx"):
    try:
        mod = importlib.import_module(m); out[m] = getattr(mod, "__version__", "yes")
    except Exception as e:
        out[m] = None
try:
    from threadwatch import sdk
    out["dll_threads"] = sdk.max_threads()
except Exception as e:
    out["dll_error"] = str(e).splitlines()[0][:200]
print(json.dumps(out))
"#;

fn tool_version(project: &Project, tool: &str) -> (bool, String) {
    let mut cmd = if let Some(root) = project.msys2() {
        let mut c = Command::new(root.join("usr").join("bin").join("bash.exe"));
        c.args(["-lc", &format!("{tool} --version | head -1")]).env("MSYSTEM", "UCRT64").env("CHERE_INVOKING", "1");
        c
    } else {
        let mut c = Command::new(tool);
        c.arg("--version");
        c
    };
    let (code, out) = runner::capture(&mut cmd);
    (code == 0, out.lines().next().unwrap_or("").to_string())
}

pub fn collect(project: &Project) -> Vec<Check> {
    let mut v = vec![];
    let ck = |name: &str, ok: bool, required: bool, detail: String, hint: &str| Check { name: name.into(), ok, required, detail, hint: hint.into() };

    v.push(ck("project folder", true, true, project.root.display().to_string(), ""));

    let probe: Option<Value> = project.python().and_then(|_| {
        let mut c = runner::python(project, &["-c", PROBE]).ok()?;
        let (code, out) = runner::capture(&mut c);
        if code == 0 { out.lines().last().and_then(|l| serde_json::from_str(l).ok()) } else { None }
    });
    match (&probe, project.python()) {
        (Some(p), Some(path)) => {
            let bits = p["bits"].as_i64().unwrap_or(0);
            v.push(ck("python 64-bit", bits == 64, true, format!("{} ({} bit) {}", p["version"].as_str().unwrap_or("?"), bits, path.display()),
                "use the python.org 64-bit Python in .venv, not a 32-bit or MSYS2 Python"));
        }
        _ => v.push(ck("python 64-bit", false, true, "not found or does not start".into(), "activate .venv or set `python` in tw.toml")),
    }

    let (g, gv) = tool_version(project, "gcc");
    v.push(ck("gcc", g, false, gv, "MSYS2 UCRT64: pacman -S mingw-w64-ucrt-x86_64-gcc (needed only to build the DLL)"));
    let (m, mv) = tool_version(project, "make");
    v.push(ck("make", m, false, mv, "MSYS2: pacman -S make (needed only to build the DLL)"));

    let dll = project.root.join("build").join("threadwatch.dll");
    let loads = probe.as_ref().and_then(|p| p["dll_threads"].as_i64());
    let detail = match (&probe, loads) {
        (_, Some(t)) => format!("loads, OpenMP reports {t} threads"),
        (Some(p), None) => p["dll_error"].as_str().unwrap_or("does not load").to_string(),
        _ => "python probe failed".into(),
    };
    v.push(ck("threadwatch.dll", dll.is_file() && loads.is_some(), true, detail, "tw build   (libgomp: pacman -S mingw-w64-ucrt-x86_64-libgomp)"));

    let has = |k: &str| probe.as_ref().and_then(|p| p[k].as_str().map(String::from));
    for (name, key, required, hint) in [
        ("numpy", "numpy", true, "pip install -e ."),
        ("fastapi + pydantic (tw run, tw serve)", "fastapi", true, "pip install fastapi uvicorn httpx"),
        ("uvicorn (tw serve)", "uvicorn", false, "pip install uvicorn"),
        ("scikit-learn (Isolation Forest)", "sklearn", false, "pip install scikit-learn"),
        ("mpi4py", "mpi4py", false, "pip install mpi4py (with MS-MPI installed)"),
    ] {
        let ver = has(key);
        v.push(ck(name, ver.is_some(), required, ver.unwrap_or_else(|| "missing".into()), hint));
    }

    match project.mpiexec() {
        Some(p) => {
            let py = project.python().unwrap_or_default();
            let (code, out) = runner::capture(Command::new(&p).args(["-n", "1"]).arg(&py).args(["-c", "print('mpi ok')"]));
            v.push(ck("mpiexec", code == 0 && out.contains("mpi ok"), false, p.display().to_string(), "install MS-MPI runtime and SDK"));
        }
        None => v.push(ck("mpiexec", false, false, "not found".into(), "install MS-MPI (runtime + SDK) or set `mpiexec` in tw.toml")),
    }

    v.push(ck("cores", true, false, format!("{} physical, {} logical", num_cpus::get_physical(), num_cpus::get()), ""));
    let series = crate::prompts::datasets::list(&project.data_root()).len();
    v.push(ck("data series", series > 0, false, format!("{series} in {}", project.cfg.data_root), "python -m threadwatch.data synth ..."));
    v
}

pub fn run(ui: &Ui, project: &Project) -> TwResult<()> {
    let checks = collect(project);
    if ui.json {
        let arr: Vec<Value> = checks.iter().map(|c| json!({"check": c.name, "ok": c.ok, "required": c.required, "detail": c.detail})).collect();
        println!("{}", Value::Array(arr));
    } else {
        for c in &checks {
            let mark = if c.ok { ui.tick() } else if c.required { ui.cross() } else { ui.warn() };
            println!("{mark} {:<38} {}", c.name, ui.dim(&c.detail));
            if !c.ok && !ui.quiet && !c.hint.is_empty() {
                println!("    {}", ui.dim(&format!("-> {}", c.hint)));
            }
            if ui.anim {
                std::thread::sleep(Duration::from_millis(60));            // the checklist ticks one by one
            }
        }
    }
    let bad = checks.iter().filter(|c| c.required && !c.ok).count();
    if bad > 0 {
        return Err(TwError::Failed(format!("{bad} required check(s) failed")));
    }
    if !ui.json {
        ui.info(&format!("\n{} toolchain ready", ui.tick()));
    }
    Ok(())
}

/// `tw version`: no Python start-up (instant); `--deep` also loads the DLL through Python.
pub fn version(ui: &Ui, project: Option<&Project>, deep: bool) -> TwResult<()> {
    let cli = env!("CARGO_PKG_VERSION");
    let pkg = project.and_then(|p| std::fs::read_to_string(p.root.join("pyproject.toml")).ok())
        .and_then(|t| t.parse::<toml::Table>().ok())
        .and_then(|t| t.get("project")?.get("version")?.as_str().map(String::from));
    let dll = project.map(|p| p.root.join("build").join("threadwatch.dll")).and_then(|p| std::fs::metadata(p).ok());
    let mut dll_ver: Option<i64> = None;
    if deep
        && let Some(p) = project
            && let Ok(mut c) = runner::python(p, &["-c", "from threadwatch import sdk; print(sdk.lib().tw_version())"]) {
                let (code, out) = runner::capture(&mut c);
                if code == 0 { dll_ver = out.lines().last().and_then(|l| l.trim().parse().ok()); }
            }
    if ui.json {
        println!("{}", json!({"tw": cli, "package": pkg, "dllBuilt": dll.is_some(), "dllVersion": dll_ver}));
    } else {
        println!("tw {cli}");
        println!("python package threadwatch {}", pkg.unwrap_or_else(|| "n/a".into()));
        match (&dll, dll_ver) {
            (Some(m), Some(v)) => println!("threadwatch.dll version {v} ({} bytes)", m.len()),
            (Some(m), None) => println!("threadwatch.dll built ({} bytes; --deep reads its version)", m.len()),
            (None, _) => println!("threadwatch.dll not built (tw build)"),
        }
    }
    Ok(())
}
