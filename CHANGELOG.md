# Changelog

## v1.0.1 (2026-12-24)
- Matrix test updated for the 100k to 500k series; authors of source [4] corrected.

## v1.0.0 (2026-12-23)
- First stable release of Threadwatch (D-01 to D-11).

## D-11
- D-11: Rust CLI `tw` (doctor, build, test, run, race, bench, results, serve, help) with interactive menus, shell and live view. Isolation Forest added to the runner and dashboard.

## D-10
- D-10 (report part): final report in English and French (`report/`). Demo script (`docs/demo.md`) and `make build`/`demo`/`bench`.
- H1 (OpenMP efficiency above 70%): supported. z-score, MAD and K-Means keep at least 82% up to 8 threads.
- H2 (parallel output equals one thread): supported.
- H3 (size below which parallel is slower): inconclusive; no size under 100k was measured.
- H4 (MPI does not beat OpenMP on one machine): rejected for MPI, supported for the hybrid half.

## D-09
- D-09: indicators, ten figures from results.csv, interpretation of H1 to H4

## D-08
- D-08: benchmark campaign (matrix, protocol, raw results.csv, machine.json, summary tables)

## D-07
- D-07: live dashboard (FastAPI SSE + vanilla JS): thread lanes, core load, throughput, race view; overhead < 2%

## D-06
- D-06: MPI file and scatter drivers with overlap rule, hybrid runs, output identical to C-1

## D-05
- D-05: OpenMP kernels with per-thread counters, output identical for 1..max threads, first scaling table
- Thread requests are capped at the logical core count; `tw_mad_ex` adds a static/dynamic schedule choice.

## D-04
- D-04: C SDK kernels (threads=1) with ctypes wrapper, equivalence < 1e-5 vs NumPy, T1 and G_lang recorded
- MAD quickselect uses a three-way partition, so flat or repeated-value windows stay linear.

## D-03
- D-03: Python sequential detectors (z-score, MAD, K-Means, Isolation Forest), metrics, first F1 and T_py table

## D-02
- D-02: literature review, NAB/SMD conversion, labelled synthetic generator (1M to 20M), data sheet

## D-01
- D-01: project sheet, repo scaffold, hello DLL and hello MPI checks passing
- Added `experiments/cpu_info.py` and `tests/python/test_cores.py` to record logical vs physical cores.
