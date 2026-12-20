"""Runtime comparison of all registered methods on the same machine (Reviewer 1).

Single-threaded BLAS (OMP/MKL/OpenBLAS threads = 1) so methods are compared
fairly.  For every method and host: one warm-up embed, then the median of
--repeats timed embeds and extracts (64x64 watermark, 512x512 hosts).

  python scripts/runtime_comparison.py --hosts Girl,airplane,tiffany --repeats 3
  python scripts/runtime_comparison.py --methods proposal --scipy-reference   # also time the original SciPy path
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def time_methods(method_ids, hosts, repeats, wm_path):
    import pandas as pd
    from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary
    from watermarklab.methods import build_methods
    wm = load_watermark_binary(wm_path, size=64)
    methods = build_methods(method_ids)
    rows = []
    for mid, m in methods.items():
        for hn in hosts:
            host = load_host_rgb(ROOT / "data" / "host" / f"{hn}.bmp")
            try:
                marked, key = m.embed(host, wm)                      # warm-up
                te, tx = [], []
                for _ in range(repeats):
                    t = time.perf_counter(); marked, key = m.embed(host, wm); te.append(time.perf_counter() - t)
                    t = time.perf_counter(); m.extract(marked, key, host_rgb=host); tx.append(time.perf_counter() - t)
                rows.append(dict(method_id=mid, method=m.name, host=hn, embed_s=statistics.median(te),
                                 extract_s=statistics.median(tx), error=""))
            except Exception as exc:  # keep the table complete
                rows.append(dict(method_id=mid, method=getattr(m, "name", mid), host=hn,
                                 embed_s=float("nan"), extract_s=float("nan"), error=f"{type(exc).__name__}: {exc}"))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    import pandas as pd
    from watermarklab.methods import BASELINE_METHOD_IDS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default=",".join(BASELINE_METHOD_IDS + ["proposal"]))
    ap.add_argument("--hosts", default="Girl,airplane,tiffany")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--watermark", default=str(ROOT / "data" / "watermark" / "wm.png"))
    ap.add_argument("--scipy-reference", action="store_true",
                    help="also time the proposal with the original scipy.linalg.hessenberg path")
    ap.add_argument("--output", default="results/runtime_comparison")
    ap.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=True)
    df = time_methods([s.strip() for s in a.methods.split(",") if s.strip()],
                      [s.strip() for s in a.hosts.split(",") if s.strip()], a.repeats, a.watermark)
    if a._child:
        df.to_csv(out / "_scipy_reference.csv", index=False)
        return
    if a.scipy_reference:
        env = dict(os.environ, WATERMARKLAB_SCIPY_HESSENBERG="1")
        subprocess.run([sys.executable, __file__, "--methods", "proposal", "--hosts", a.hosts, "--repeats",
                        str(a.repeats), "--watermark", a.watermark, "--output", a.output, "--_child"], env=env, check=True)
        ref = pd.read_csv(out / "_scipy_reference.csv")
        ref["method_id"] = "proposal (original SciPy path)"
        df = pd.concat([df, ref], ignore_index=True)
    df.to_csv(out / "runtime_per_host.csv", index=False)
    s = df.groupby(["method_id", "method"], sort=False)[["embed_s", "extract_s"]].mean().reset_index()
    s.to_csv(out / "runtime_summary.csv", index=False)
    with open(out / "runtime_summary.md", "w") as f:
        f.write("| Method | Embedding (s) | Extraction (s) |\n|---|---|---|\n")
        for _, r in s.iterrows():
            f.write(f"| {r['method_id']} | {r['embed_s']:.3f} | {r['extract_s']:.3f} |\n")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
