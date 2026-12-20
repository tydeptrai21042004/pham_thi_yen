"""Check that the optimised proposal is bit-identical to the original SciPy path.

For each host/watermark: embed + extract (clean and attacked) with
scipy.linalg.hessenberg, then with the low-overhead LAPACK path, and require
identical watermarked pixels, flags, H positions and extracted watermarks.

  python scripts/verify_fast_proposal_equivalence.py                 # 12 hosts x W1,W2
  python scripts/verify_fast_proposal_equivalence.py --hosts tiffany --watermarks W1
"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import watermarklab.methods.fast_hessenberg as FH
from watermarklab.common.attack import AttackConfig, apply_attack
from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary
from watermarklab.methods.proposal_qh_dwt_hess import ProposalQHDWTHess

HOSTS = "Girl,airplane,athens,baboon,butfly,house,manhatan,milkdrop,pepper,safari,sailboat,tiffany"
WMS = {"W1": "wm.png", "W2": "Cc.logo.circle.png"}
ATTACKS = [AttackConfig("jpeg50", "jpeg", {"quality": 50}),
           AttackConfig("gauss0.003", "gaussian_noise_var", {"variance": 0.003, "seed": 7}),
           AttackConfig("median3", "median_filter", {"size": 3}),
           AttackConfig("rotation10", "rotation", {"degrees": 10.0}),
           AttackConfig("histeq", "hist_equalization", {})]


def run(host, wm, use_scipy):
    FH._USE_SCIPY = use_scipy
    FH._CACHE.clear()
    m = ProposalQHDWTHess()
    t = time.perf_counter(); marked, key = m.embed(host, wm); te = time.perf_counter() - t
    t = time.perf_counter(); clean = m.extract(marked, key, host_rgb=None); tx = time.perf_counter() - t
    attacked = [m.extract(apply_attack(marked, a), key, host_rgb=None) for a in ATTACKS]
    return marked, key, [clean] + attacked, te, tx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", default=HOSTS)
    ap.add_argument("--watermarks", default="W1,W2")
    ap.add_argument("--output", default="results/fast_proposal_equivalence.csv")
    a = ap.parse_args()
    rows = []
    for wn in a.watermarks.split(","):
        wm = load_watermark_binary(ROOT / "data" / "watermark" / WMS[wn], size=64)
        for hn in a.hosts.split(","):
            host = load_host_rgb(ROOT / "data" / "host" / f"{hn}.bmp")
            mo, ko, eo, teo, txo = run(host, wm, True)
            mf, kf, ef, tef, txf = run(host, wm, False)
            rows.append(dict(host=hn, watermark=wn, image_identical=bool(np.array_equal(mo, mf)),
                             flags_identical=ko.flags == kf.flags, hpos_identical=ko.hpos_list == kf.hpos_list,
                             extractions_identical=all(np.array_equal(x, y) for x, y in zip(eo, ef)),
                             embed_s_scipy=teo, embed_s_fast=tef, extract_s_scipy=txo, extract_s_fast=txf))
            print(rows[-1], flush=True)
    FH._USE_SCIPY = False
    d = pd.DataFrame(rows)
    out = ROOT / a.output; out.parent.mkdir(parents=True, exist_ok=True); d.to_csv(out, index=False)
    ok = bool(d[["image_identical", "flags_identical", "hpos_identical", "extractions_identical"]].all().all())
    print(d[["embed_s_scipy", "embed_s_fast", "extract_s_scipy", "extract_s_fast"]].mean().round(3).to_string())
    print("ALL BIT-IDENTICAL:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
