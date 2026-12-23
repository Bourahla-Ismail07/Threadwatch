"""D-11.1 - one detection run from the command line, for the `tw` CLI (and for scripts).

    python -m threadwatch.runner --dataset syn_5M --detector mad --mode omp -t 4 \\
        --progress runs/abc123/progress.bin --vs-c1

It wraps the same run manager as the dashboard (D-07), so thresholds, flags, F1 and speed-ups are computed by the
same code. It writes `meta.json` next to the progress file before the run starts, lets the run fill `progress.bin`
(int64 counters, thread t at index t*8), and prints exactly ONE JSON line on stdout:

    {"status": "ok", "mode": "OMP-4", "elapsedMs": 2741.0, "dllMs": 2733.2, "f1": 0.91, "identical": true, ...}

or, on failure, {"status": "error", "code": "...", "message": "..."} with exit code 1 (2 for a rejected request).
Everything else goes to stderr. No detection logic lives here.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

MODES = ("py-seq", "c1", "omp", "mpi", "hyb")
DETECTORS = ("zscore", "mad", "kmeans", "iforest")


def _out(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="threadwatch.runner", description=__doc__.split("\n\n")[0])
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--detector", choices=DETECTORS, default="mad")
    ap.add_argument("--mode", choices=MODES, default="c1")
    ap.add_argument("-t", "--threads", type=int, default=1, help="OpenMP threads per rank (omp, hyb)")
    ap.add_argument("-q", "--ranks", type=int, default=1, help="MPI ranks (mpi, hyb)")
    ap.add_argument("--input", choices=("file", "scatter"), default="file", help="MPI input mode")
    ap.add_argument("-w", "--window", type=int, default=256)
    ap.add_argument("-s", "--stride", type=int, default=1)
    ap.add_argument("--root", default=None, help="folder with <dataset>.f32 (default: TW_DATA or data/series)")
    ap.add_argument("--progress", help="path of progress.bin to write; meta.json goes in the same folder")
    ap.add_argument("--vs-c1", action="store_true", help="run C-1 first: T1, speed-up and the identical check")
    ap.add_argument("--save-scores", help="write the score array (.npy), e.g. as the reference of a race")
    ap.add_argument("--ref-scores", help="reference scores (.npy) from a C-1 run: sets `identical`")
    ap.add_argument("--t1-ms", type=float, help="C-1 time in ms (a race passes it): sets speedup and efficiency")
    ap.add_argument("--allow-oversubscribe", action="store_true")
    ap.add_argument("--mpiexec", default="mpiexec")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        from threadwatch.data.loader import DATA_ROOT
        from threadwatch.service.runs import ApiError, RunManager, RunRequest, Settings
    except ImportError as e:                                   # fastapi/pydantic missing, wrong env ...
        _out({"status": "error", "code": "import", "message": f"{e} (pip install -e . and pip install fastapi uvicorn httpx)"})
        return 1

    if a.progress and Path(a.progress).name != "progress.bin":
        _out({"status": "error", "code": "bad_progress", "message": "--progress must end in progress.bin"})
        return 2
    run_dir = Path(a.progress).parent if a.progress else Path(tempfile.mkdtemp(prefix="tw-run-"))
    cfg = Settings(data_root=Path(a.root) if a.root else Path(DATA_ROOT), runs_root=run_dir.parent, w=a.window, s=a.stride,
                   mpiexec=a.mpiexec)
    try:
        mgr = RunManager(cfg)
        mode = {"py-seq": "PY-SEQ", "c1": "C-1", "omp": "OMP", "mpi": "MPI", "hyb": "HYB"}[a.mode]
        threads, ranks = (a.threads if mode in ("OMP", "HYB") else 1), (a.ranks if mode in ("MPI", "HYB") else 1)
        req = RunRequest(dataset=a.dataset, detector=a.detector, mode=mode, threads=threads, ranks=ranks,
                         inputMode=a.input if ranks > 1 else "file", allowOversubscribe=a.allow_oversubscribe)
        mgr.validate(req)

        ref, t1 = None, a.t1_ms
        if a.ref_scores:
            import numpy as np
            ref = np.load(a.ref_scores)
        if a.vs_c1 and mode in ("OMP", "MPI", "HYB"):
            base = RunRequest(dataset=a.dataset, detector=a.detector, mode="C-1", allowOversubscribe=True)
            r1 = mgr.create(base, keep_scores=True)
            r1.dir = Path(tempfile.mkdtemp(prefix="tw-ref-"))
            r1.execute()
            if r1.error:
                _out({"status": "error", "code": r1.error["code"], "message": "C-1 reference failed: " + r1.error["message"]})
                return 1
            ref, t1 = r1.scores, r1.result["ms"]
            shutil.rmtree(r1.dir, ignore_errors=True)

        x, _ = mgr.store.open(a.dataset)
        n = len(x)
        nw = (n - a.window) // a.stride + 1
        run = mgr.create(req, ref_scores=ref, t1_ms=t1, keep_scores=bool(a.save_scores))
        run.dir, run.keep_dir = run_dir, True
        run_dir.mkdir(parents=True, exist_ok=True)
        slots = 1 if a.detector == "iforest" else ranks * threads
        (run_dir / "meta.json").write_text(json.dumps({"label": req.label, "windows": nw, "slots": slots,
                                                       "ranks": ranks, "threads": threads}))
        run.execute()
    except ApiError as e:
        _out({"status": "error", "code": e.code, "message": e.message})
        return 2 if e.status < 500 else 1
    except ValueError as e:                                    # pydantic validation of the request
        _out({"status": "error", "code": "bad_request", "message": str(e).splitlines()[-1] if str(e) else "bad request"})
        return 2
    except Exception as e:                                     # noqa: BLE001 - one JSON line, whatever happens
        _out({"status": "error", "code": "failed", "message": f"{type(e).__name__}: {e}"})
        return 1
    if run.error:
        _out({"status": "error", **run.error})
        return 1
    if a.save_scores and run.scores is not None:
        import numpy as np
        np.save(a.save_scores, run.scores)
    if not a.progress:                                         # nobody will read the counters: no leftovers
        shutil.rmtree(run_dir, ignore_errors=True)
    r = run.result
    _out({"status": "ok", "mode": r["mode"], "elapsedMs": r["ms"], "dllMs": r.get("dllMs"), "commMs": r.get("commMs"),
          "f1": r["f1"], "precision": r["precision"], "recall": r["recall"], "eventRecall": r["eventRecall"],
          "identical": r["identical"], "speedup": r["speedup"], "efficiency": r["efficiency"], "t1Ms": r["t1Ms"],
          "throughputSps": r["throughputSps"], "flags": r["flags"], "threshold": r["threshold"],
          "n": r["n"], "windows": r["nw"], "dataset": r["dataset"], "detector": r["detector"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
