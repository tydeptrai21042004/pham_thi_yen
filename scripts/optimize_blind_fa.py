"""Firefly Algorithm for the blind proposal (training hosts only).

Search space (normalised to [0,1]^3):
    ll_step_ratio in [0.3, 2.5], T in [20, 500], ll_weight in [0.5, 4.0]
For every firefly the global step q is calibrated so that the mean RGB
PSNR on data/host_train equals --target-psnr (the PSNR error is measured, with infeasible solutions penalized).  Brightness = 1 - mean BER over a training attack
subset (scripts/run_blind_revision_experiments.TRAIN_ATTACKS).

FA settings follow the manuscript: beta0=1, gamma=1, alpha=0.01 (in normalised
units), population --pop, iterations --iters.

  python scripts/optimize_blind_fa.py --target-psnr 40 --pop 10 --iters 10 --workers 4
  python scripts/optimize_blind_fa.py --pop 3 --iters 1 --max-train 2      # smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from watermarklab.common.attack import apply_attack  # noqa: E402
from watermarklab.common.io_utils import list_image_files, load_host_rgb, load_watermark_binary  # noqa: E402
from watermarklab.common.metrics import ber, psnr  # noqa: E402
from watermarklab.methods.proposal_blind_hess import BlindHessParams, ProposalBlindHess  # noqa: E402
from run_blind_revision_experiments import TRAIN_ATTACKS, WATERMARKS, load_wm, EXPERIMENT_KEY, calibrate, write_json, train_paths, load_host  # noqa: E402

LOW = np.array([0.3, 20.0, 0.5])
HIGH = np.array([2.5, 500.0, 4.0])
_CTX = {}


def _init(max_train, target):
    paths = list_image_files(ROOT / "data" / "host_train")[: max_train or None]
    _CTX["hosts"] = [load_host_rgb(p) for p in paths]
    _CTX["wms"] = [load_wm(w, 32) for w in WATERMARKS]
    _CTX["target"] = target


def decode(x):
    v = LOW + np.clip(x, 0, 1) * (HIGH - LOW)
    return BlindHessParams(ll_step_ratio=float(v[0]), T=float(v[1]), ll_weight=float(v[2]), resync=False)


def evaluate(x):
    p = decode(x)
    hosts, wms, target = _CTX["hosts"], _CTX["wms"], _CTX["target"]
    c = calibrate(lambda q: ProposalBlindHess(replace(p,q=q), secret=EXPERIMENT_KEY),
                  target, hosts, wms, .1, 1600., grid=7, refine=7)
    p = replace(p,q=c["strength"])
    m = ProposalBlindHess(p, secret=EXPERIMENT_KEY)
    bers = []
    for h in hosts:
        for wm in wms:
            marked, key = m.embed(h,wm)
            bers += [ber(wm,m.extract(apply_attack(marked,a),key)) for a in TRAIN_ATTACKS]
    raw = float(np.mean(bers))
    # Feasibility dominates BER if train PSNR misses tolerance.
    score = raw if c["train_error"]<=.5 else 1.+c["train_error"]+raw
    return score,p,raw,c["train_psnr"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-psnr", type=float, default=40.0)
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", default="results/blind_fa_params.json")
    a = ap.parse_args()
    if a.pop<1 or a.iters<0 or a.workers<1: ap.error("Invalid FA settings")
    rng = np.random.default_rng(a.seed)
    X = rng.random((a.pop, 3))
    X[0] = (np.array([0.5, 150.0, 2.0]) - LOW) / (HIGH - LOW)       # include the reference design
    ex = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.max_train, a.target_psnr)) if a.workers > 1 else None
    if ex is None:
        _init(a.max_train, a.target_psnr)
    run = (lambda xs: list(ex.map(evaluate, xs))) if ex else (lambda xs: [evaluate(x) for x in xs])
    res = run(list(X))
    f = np.array([r[0] for r in res]); P = [r for r in res]
    history = []
    for it in range(a.iters):
        Xn = X.copy()
        for i in range(a.pop):
            for j in range(a.pop):
                if f[j] < f[i]:                                  # j is brighter (lower BER)
                    r2 = float(np.sum((X[i] - X[j]) ** 2))
                    beta = a.beta0 * math.exp(-a.gamma * r2)
                    Xn[i] = Xn[i] + beta * (X[j] - Xn[i]) + a.alpha * rng.normal(size=3)
        Xn = np.clip(Xn, 0, 1)
        res = run(list(Xn))
        fn = np.array([r[0] for r in res])
        better = fn < f
        X[better], f[better] = Xn[better], fn[better]
        P = [res[i] if better[i] else P[i] for i in range(a.pop)]
        best = int(np.argmin(f))
        history.append(dict(iteration=it + 1, best_train_ber=P[best][2], train_psnr=P[best][3], objective=float(f[best])))
        print(f"iter {it + 1}: best train BER {P[best][2]:.4f}  {P[best][1].to_dict()}", flush=True)
    if ex:
        ex.shutdown()
    best = int(np.argmin(f))
    payload = dict(target_psnr=a.target_psnr, best_train_ber=P[best][2], train_psnr=P[best][3],
                   params=replace(P[best][1],resync=True).to_dict(), training_resync=False,
                   experiment_key=EXPERIMENT_KEY, pilot=bool(a.max_train),
                   seed=a.seed, population=a.pop, iterations=a.iters, history=history,
                   training_hosts=[p.name for p in train_paths(a.max_train)],
                   training_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in train_paths(a.max_train)},
                   calibration_tolerance=.5, feasible=abs(P[best][3]-a.target_psnr)<=.5)
    outp = ROOT / a.output
    outp.parent.mkdir(parents=True, exist_ok=True)
    write_json(outp,payload)
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
