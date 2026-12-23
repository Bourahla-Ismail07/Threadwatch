# `tw`: the Threadwatch command line

`tw` builds, tests, runs, races and benchmarks Threadwatch from the terminal. It only orchestrates and displays:
it starts `make`, `pytest`, `python -m threadwatch.runner` and `mpiexec` as processes and reads `progress.bin`;
it never computes a detection.

## Install (Windows PowerShell, once)

```powershell
winget install Rustlang.Rustup          # then open a new terminal
cd crates\tw-cli
cargo build --release
copy target\release\tw.exe ..\..\tw.exe  # or add target\release to PATH
cd ..\..
.\tw.exe doctor
```

Optionally copy `tw.toml.example` to `tw.toml` (python, mpiexec and MSYS2 paths). `tw build` runs `make` through
`C:\msys64` (UCRT64) automatically when it exists, so it works from plain PowerShell.

## The shell

`tw` with no command on a terminal (or `tw shell`) opens a shell: the banner, then a prompt where you type commands
one after another.

```
threadwatch-cli> run -d syn_1M --detector mad --mode omp -t 4
threadwatch-cli> race -d syn_5M --detector mad --modes c1,omp4,mpi4,hyb2x2
threadwatch-cli> tw help run
threadwatch-cli> exit
```

* Commands are the normal ones, with or without a leading `tw` (`tw run ...`, `.\tw.exe run ...` and `run ...` are the same).
* `help`, `?`, `-h`, `--help`, `-help` show the overview; `help <command>` shows one command; `menu` opens the old
  one-shot menu; `clear` clears the screen; `exit`, `quit` or Ctrl-D leave.
* Tab completes commands, flags, flag values (`--detector i` becomes `iforest`) and series names after `-d`.
  Up and down arrows recall earlier lines.
* An error or a cancelled run (q or Ctrl-C) returns to the prompt; it never closes the shell. Ctrl-C at the prompt clears the line.
* With piped input there is no banner and no prompt, so scripts and tests can drive it:
  `printf 'version\nexit\n' | tw shell`.
* **A window of its own:** double-click `tw.exe` (Windows opens a console for it), or double-click `tw-shell.cmd` (next to
  `tw.exe`), which opens one from any terminal. A program started from PowerShell runs in that same window, which is how
  every command-line program behaves.

The look is the "Panel" style of `docs/design/Threadwatch_CLI_Animations.html`: rounded boxes, teal-to-blue gradient
bars, a boxed banner and result. It needs a UTF-8 terminal with colour (Windows Terminal is fine). Without colour,
UTF-8, a terminal, or with `--plain`, `--no-anim`, `--json` or `NO_COLOR`, the same information is printed as plain lines.

## Commands

| Command | What it does |
|---|---|
| `tw shell` | The interactive shell (default for `tw` on a terminal) |
| `tw doctor` | Checks Python 64-bit, gcc, make, the DLL, numpy, fastapi, scikit-learn, mpi4py, mpiexec, data |
| `tw build` | `make build/threadwatch.dll` with a spinner; errors shown in full |
| `tw test [--sdk] [--py] [--mpi] [--all]` | pytest with live progress, then `mpiexec -n 2` and `-n 4` tests; one summary table |
| `tw run` | One run with a live view (thread lanes, throughput, core load); menus for missing parameters |
| `tw race` | Modes one after another on the same data, then a speed-up table |
| `tw bench [--resume] [-- ...]` | The D-08 campaign (`experiments/run_matrix.py`); nothing is drawn while a cell is timed |
| `tw results [--detector d] [-d series]` | Medians, speed-up and efficiency from `results.csv` |
| `tw serve [--port n]` | Starts the dashboard and prints the URL |
| `tw version [--deep]` | CLI, package and DLL versions (instant; `--deep` loads the DLL through Python) |
| `tw help [command]`, `tw completions <shell>` | Help and shell completion |

Global flags: `--no-anim`, `--plain`, `--json`, `--yes`, `-q/--quiet`. `NO_COLOR` and `TW_REDUCED_MOTION=1` are honoured.
Exit codes: 0 success, 1 a step failed, 2 usage error or missing flags, 130 cancelled.

## Examples

```powershell
tw run -d syn_5M --detector mad --mode omp -t 4
tw run -d syn_5M --detector kmeans --mode hyb --ranks 2 -t 2 --yes
tw run -d syn_5M --detector iforest --mode omp -t 4
tw race -d syn_5M --detector mad --modes c1,omp4,mpi4,hyb2x2
tw test --all
tw results --detector mad
```

Detectors: `zscore`, `mad`, `kmeans` (needs `python -m threadwatch.mpi.make_model --all` once), `iforest`
(C features, scoring in scikit-learn with `n_jobs` = threads; runs as C-1 or OMP-p only; one progress counter).
`tw run` with MPI/HYB asks the runner to use `mpiexec`; `--ranks q` and `-t p` must satisfy q x p <= logical cores
unless `--allow-oversubscribe`.

## How a run works

`tw run` starts `python -m threadwatch.runner ... --progress runs/tw-<id>/progress.bin`. The runner writes `meta.json`
(label, windows, slots, ranks, threads) and fills `progress.bin` (int64 counters, thread t at index t*8). `tw` reads
both read-only at 10 Hz. The runner prints exactly one JSON line with the result (`--json` shows it). The run folder
is deleted afterwards, also on cancel.

## Cancelling (checked once on Windows; see below)

`q`, Esc or Ctrl-C stops a run. `tw` then kills only the processes it started itself: `taskkill /PID <pid> /T /F` on
Windows, the child's own process group on Linux (children are started with `process_group(0)`, killed with SIGKILL via
`kill -KILL -- -<pgid>`). PIDs 0 and 1 are refused. No name or command-line matching is used anywhere (no `pkill -f`,
`pgrep -f`, `killall`); a unit test scans the source for these. Then `runs/tw-<id>` is deleted and `tw` exits with 130.

### Checks still pending

Done on Windows: `tw run -d syn_5M --detector mad --mode mpi --ranks 2 --yes`, stopped after a few seconds: no `python` or
`mpiexec` left, `runs\` empty, exit code 130.

1. The same with the other key (q and Ctrl-C), and with `--mode hyb --ranks 2 -t 2`.
2. `tw serve`, then Ctrl-C: the Python process must disappear.
3. Terminal restored after `q` in the live view (cursor visible, normal screen).
4. In the shell: cancel a run with q, then start another one; it must run normally (the Ctrl-C flag is reset per command).

## Tests

`cd crates\tw-cli; cargo test`: unit tests (pytest line parser, progress reader, config, prompt rules, results
summary, help overview, the shell's line splitting, aliases and Tab completion) and smoke tests that start no run and
send no signal (including `tw shell` driven by piped input).
