"""Isolation Forest for the live service and the runner: features in C (OpenMP), scoring in scikit-learn.

`threads` is the OpenMP team for the features stage and `n_jobs` for scikit-learn. Scores are the D-03 scores
(`-score_samples`, higher = more anomalous). scikit-learn has no progress hook, so the scoring stage runs in
chunks and the counter in slot 0 advances once per chunk; the features stage has no counters. The model is fitted
once per series on a sample of windows (100 contiguous pieces, 100k windows, seed 0), like the D-03 fit sample.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np

CHUNK = 100_000          # windows per scikit-learn call = progress granularity


def fit_iforest(features, seed: int = 0):
    from sklearn.ensemble import IsolationForest
    F = np.ascontiguousarray(features, np.float32)
    if F.ndim != 2 or len(F) == 0:
        raise ValueError("features must be a non-empty 2D array")
    return IsolationForest(n_estimators=100, max_samples=min(256, len(F)), random_state=seed, n_jobs=1).fit(F)


def fit_on_series(x, w: int, s: int, sample_windows: int = 100_000, pieces: int = 100, seed: int = 0):
    from threadwatch import sdk
    nw = (len(x) - w) // s + 1
    m = min(nw, sample_windows)
    k = max(1, min(pieces, m))
    cw = max(1, m // k)
    parts = []
    for j in range(k):
        a = 0 if k == 1 else j * (nw - cw) // (k - 1)
        seg = np.asarray(x[a * s:(a + cw - 1) * s + w])
        parts.append(sdk.window_features(seg, w, s, threads=1)[0])
    return fit_iforest(np.concatenate(parts), seed)


class IForestEngine:
    name = "iforest"

    def live_scores(self, detector: str) -> bool:
        return True

    def compute(self, detector, x, w, s, threads, progress=None, out=None, model=None):
        from threadwatch import sdk
        if model is None:
            raise ValueError("iforest needs a fitted model")
        t0 = perf_counter()
        feats, _ = sdk.window_features(x, w, s, threads=threads)
        nw = len(feats)
        out = np.empty(nw, np.float32) if out is None else out
        model.set_params(n_jobs=int(threads))
        for a in range(0, nw, CHUNK):
            b = min(a + CHUNK, nw)
            out[a:b] = -model.score_samples(feats[a:b])
            if progress is not None:
                progress[0] = b
        return out, (perf_counter() - t0) * 1000.0
