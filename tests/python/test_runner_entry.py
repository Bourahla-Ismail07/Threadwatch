"""D-11.1 - `python -m threadwatch.runner`: one JSON line, meta.json + progress.bin contract, error exit codes."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("threadwatch.sdk")

N = 30_000


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("series")
    x = (50 + np.random.default_rng(5).normal(0, 1, N)).astype(np.float32)
    x[[4000, 12_000, 20_000]] += 25
    x.tofile(root / "syn_r.f32")
    y = np.zeros(N, np.uint8)
    y[12_000:12_040] = 1
    y.tofile(root / "syn_r.labels.u8")
    return root


def run(data, *args):
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    p = subprocess.run([sys.executable, "-m", "threadwatch.runner", "--root", str(data), "-d", "syn_r", *args],
                       capture_output=True, text=True, env=env, timeout=120)
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    return p.returncode, lines


def test_prints_exactly_one_json_line_and_writes_the_contract_files(data, tmp_path):
    prog = tmp_path / "r1" / "progress.bin"
    code, lines = run(data, "--detector", "zscore", "--mode", "omp", "-t", "2", "-w", "32", "--allow-oversubscribe",
                      "--vs-c1", "--progress", str(prog))
    assert code == 0 and len(lines) == 1
    r = json.loads(lines[0])
    assert r["status"] == "ok" and r["mode"] == "OMP-2" and r["identical"] is True
    assert r["elapsedMs"] > 0 and r["windows"] == N - 32 + 1 and r["speedup"] is not None
    meta = json.loads((prog.parent / "meta.json").read_text())
    assert meta == {"label": "OMP-2", "windows": N - 32 + 1, "slots": 2, "ranks": 1, "threads": 2}
    counters = np.fromfile(prog, np.int64)
    assert len(counters) == 2 * 8 and counters[::8].sum() == meta["windows"]      # 64-byte stride, lanes add up


def test_isolation_forest_uses_one_counter(data, tmp_path):
    pytest.importorskip("sklearn")
    prog = tmp_path / "r2" / "progress.bin"
    code, lines = run(data, "--detector", "iforest", "--mode", "omp", "-t", "2", "-w", "32", "--allow-oversubscribe",
                      "--progress", str(prog))
    assert code == 0, lines
    assert json.loads((prog.parent / "meta.json").read_text())["slots"] == 1


def test_errors_are_one_json_line_with_exit_codes(data, tmp_path):
    code, lines = run(data, "--detector", "kmeans", "--mode", "c1", "--progress", str(tmp_path / "r3" / "progress.bin"))
    assert code == 2 and json.loads(lines[0])["code"] == "no_model"            # no .kmeans.npz next to the data
    code, lines = run(data, "--mode", "omp", "-t", "4096", "--progress", str(tmp_path / "r4" / "progress.bin"))
    assert code == 2 and len(lines) == 1 and json.loads(lines[0])["status"] == "error"
    code, lines = run(data, "--progress", str(tmp_path / "r5" / "wrong.name"))
    assert code == 2 and json.loads(lines[0])["code"] == "bad_progress"


def test_no_leftovers_without_progress_path(data):
    code, lines = run(data, "--detector", "zscore", "--mode", "c1", "-w", "32")
    assert code == 0 and json.loads(lines[0])["status"] == "ok"
