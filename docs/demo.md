# Demonstration (about 10 minutes)

Use mains power and the same power plan as the benchmark campaign. Keep a screen recording as a fallback.

## Before the session

In an MSYS2 UCRT64 shell, from the repo root (setup steps are in the [README](../README.md)):

```bash
make build
make test
```

In PowerShell with the venv active, create the data and the K-Means models once:

```powershell
python -m threadwatch.data all
python -m threadwatch.mpi.make_model --all
```

## Script

| Time | Step | Show |
|---|---|---|
| 1 min | Problem | a long server-metric series, the anomalies, why time matters |
| 1 min | Python baseline | `python -m threadwatch.runner` on 1M samples (options in [cli.md](cli.md)), or `.\tw.exe run`: the time |
| 1 min | SDK | `sdk/include/`, then the same detector in C on one thread (T1) |
| 4 min | Live run | `make demo`, open <http://127.0.0.1:8000>, race on `syn_5M`: C-1, OMP-4, OMP-8, MPI-4, HYB-2x4. Point at thread lanes, core bars, throughput, speedup and efficiency |
| 2 min | Results | figures F1, F3 and F7 from the report, and one case where parallel is not faster |
| 1 min | Conclusion | when parallelism pays off, identical outputs, the limits |

Stop the dashboard with Ctrl-C.

`make bench` runs the full benchmark campaign. It is long, writes to `experiments/out/`, and is **not** part of the demonstration.
