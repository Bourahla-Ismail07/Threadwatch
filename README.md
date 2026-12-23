<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/logo-dark.png">
    <img src="docs/img/logo-light.png" alt="Threadwatch: same detections, in a fraction of the time" width="640">
  </picture>
</p>

# Threadwatch

Parallel anomaly detection in long server-metric time series with OpenMP, MPI and hybrid parallelism. The kernels are written in C (built as a DLL), called from Python, and driven from a Rust command line (`tw`) or a live web dashboard.

**Author:** Ismail Ahmed Abdelaziz Bourahla, 4th-year Computer Science Engineering student (AI specialisation).

[Final report (EN)](report/report.pdf) · [Rapport (FR)](report/report-fr.pdf) · [Results](docs/results.md) · [CLI](docs/cli.md) · [Architecture](docs/system-architecture.md) · [License](LICENSE)

## What is inside

| Part | Content |
|---|---|
| Detectors | rolling z-score, rolling median/MAD, K-Means distance, Isolation Forest (scikit-learn scoring) |
| Execution modes | sequential Python, sequential C (the reference), OpenMP, MPI, hybrid MPI + OpenMP |
| `sdk/` | C11 + OpenMP kernels and their public header |
| `python/threadwatch/` | wrappers, data tools, MPI driver, dashboard service |
| `crates/tw-cli/` | the `tw` command line |
| `experiments/` | benchmark campaign, analysis, raw results and figures |

## Results

Measured on one machine (Intel Core i5-12450HX, 8 physical and 12 logical cores, Windows 11, MS-MPI), window 256, stride 1, synthetic series.

| Kernel | Series | OpenMP speedup, 12 threads vs 1 C thread | Gain from Python to 1 C thread |
|---|---|---|---|
| z-score | 5M | 10.1× | 4.1× (at 2M) |
| MAD | 2M | 10.6× | 1.4× (at 1M) |
| K-Means distance | 2M | 9.5× | 5.7× (at 2M) |
| Isolation Forest | up to 2M | at most 1.21× | 1.5× (at 2M) |

| Hypothesis | Outcome |
|---|---|
| H1: OpenMP efficiency above 70% up to the physical cores (z-score, MAD) | supported |
| H2: parallel output equals the one-thread output | supported |
| H3: below some size, parallel is slower than one thread | inconclusive (no size under 100k measured) |
| H4: MPI does not beat OpenMP on one machine; hybrid helps when tuned | MPI half rejected, hybrid half supported |

Limits: one laptop with a hybrid CPU, and the one-thread reference was not pinned to a performance core, so the speedups may be on the generous side. Details are in the report.

## Setup (Windows)

| Step | Where | Command |
|---|---|---|
| 1. Compiler | MSYS2 UCRT64 shell | `pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make mingw-w64-ucrt-x86_64-libgomp` |
| 2. MPI | Windows | install the MS-MPI runtime (`msmpisetup.exe`) and SDK (`msmpisdk.msi`) |
| 3. Python 3.10+ (64-bit, from python.org) | PowerShell | `python -m venv .venv` then `.venv\Scripts\Activate.ps1` |
| 4. Packages | PowerShell, venv active | `pip install numpy pandas scikit-learn scipy matplotlib mpi4py fastapi uvicorn psutil pyyaml httpx pytest ruff` then `pip install -e .` |
| 5. Build the DLL | MSYS2 UCRT64 shell | `make build/threadwatch.dll` |
| 6. Data | PowerShell, venv active | `python -m threadwatch.data all` |
| 7. Tests | PowerShell, venv active | `python -m pytest tests/python -q` |

- `cannot find -lgomp`: install `libgomp` (step 1).
- The MSYS2 Python cannot build `mpi4py`; use the python.org build.
- Rebuild the DLL after any change in `sdk/`, with no Python session holding it open.

`data/` is not versioned. Sources, licences and plots are in [`docs/data.md`](docs/data.md).

## Command line

Needs Rust (`winget install Rustlang.Rustup`, then a new terminal).

```powershell
cd crates\tw-cli
cargo build --release
copy target\release\tw.exe ..\..\tw.exe
cd ..\..
.\tw.exe doctor
```

```powershell
.\tw.exe                      # interactive shell
.\tw.exe run                  # one run, menus ask for what is missing
.\tw.exe run -d syn_5M --detector mad --mode omp -t 4
.\tw.exe race -d syn_5M --detector mad --modes c1,omp4,mpi4,hyb2x2
.\tw.exe test --all
.\tw.exe results --detector mad
```

K-Means needs its models once: `python -m threadwatch.mpi.make_model --all`. All commands are listed in [`docs/cli.md`](docs/cli.md).

## Dashboard

```powershell
python -m uvicorn threadwatch.service.app:app --port 8000
```

Then open <http://localhost:8000>. See [`docs/dashboard.md`](docs/dashboard.md).

## Reproduce the measurements

```powershell
python experiments/run_matrix.py --dry-run    # cells and time estimate
python experiments/run_matrix.py              # the campaign, resumes if interrupted
python experiments/summarize.py               # summary tables
python experiments/run_analysis.py            # figures and docs/results.md
```

This rewrites the files in `experiments/out/`. Protocol: [`docs/benchmark-campaign.md`](docs/benchmark-campaign.md).

## License and citation

Copyright (c) 2026 Ismail Ahmed Abdelaziz Bourahla. Public for non-commercial academic, research and study use only, under the [Threadwatch Academic Non-Commercial License](LICENSE). This is not an open-source license.

Work that uses or builds on this project **must cite it** (see [`CITATION.cff`](CITATION.cff)):

> Bourahla, I. A. A. (2026). *Threadwatch: parallel anomaly detection in server-metric time series with OpenMP, MPI and hybrid parallelism.* https://github.com/Bourahla-Ismail07/Threadwatch

Parts of the code and documentation were developed with the assistance of Claude (Anthropic).
