"""Fit the K-Means model once and save it for `threadwatch.mpi.run --detector kmeans --model`.

  python -m threadwatch.mpi.make_model --dataset syn_5M          # writes <root>/syn_5M.kmeans.npz
  python -m threadwatch.mpi.make_model --all                     # every series in the data folder

Same recipe as D-03: 100k-window sample, k = 8, seed 0, features [mean, std, min, max].
"""
import argparse
from pathlib import Path

import numpy as np

from .. import sdk
from ..data.loader import DATA_ROOT
from ..detectors.ml import fit_models


def main(argv=None):
    ap = argparse.ArgumentParser(prog="threadwatch.mpi.make_model")
    ap.add_argument("--dataset")
    ap.add_argument("--all", action="store_true", help="fit a model for every <name>.f32 in --root")
    ap.add_argument("--force", action="store_true", help="refit models that already exist")
    ap.add_argument("--root", default=str(DATA_ROOT))
    ap.add_argument("--w", type=int, default=256)
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--sample", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="default: <root>/<dataset>.kmeans.npz (single dataset only)")
    a = ap.parse_args(argv)
    if bool(a.all) == bool(a.dataset):
        ap.error("give --dataset NAME or --all")
    names = sorted(p.stem for p in Path(a.root).glob("*.f32")) if a.all else [a.dataset]
    for name in names:
        out = Path(a.out) if (a.out and not a.all) else Path(a.root) / f"{name}.kmeans.npz"
        if out.exists() and not a.force and a.all:
            print(f"skip {out.name} (exists; --force to refit)")
            continue
        x = np.memmap(Path(a.root) / f"{name}.f32", np.float32, "r")
        if len(x) < a.w + a.k:
            print(f"skip {name}: too short for w={a.w}, k={a.k}")
            continue
        feats, _ = sdk.window_features(np.ascontiguousarray(x), a.w, a.s, threads=1)
        rng = np.random.default_rng(a.seed)
        idx = np.sort(rng.choice(len(feats), size=min(a.sample, len(feats)), replace=False))
        cen, scale, _ = fit_models(feats[idx], k=a.k, seed=a.seed)
        np.savez(out, centroids=cen, scale=scale)
        print(f"saved {out}: centroids {cen.shape}, scale {scale.shape}")


if __name__ == "__main__":
    main()
