"""Side-information size and protection report (Reviewer 1 / Reviewer 4 #7).

For each host: legacy key size (pickle), compact packed size, sealed
(AES-256-GCM) size; checks that extraction with the decrypted key is
bit-identical, that a wrong secret is rejected and that a 1-byte change is rejected.

  python scripts/side_info_report.py --hosts Girl,airplane,tiffany
"""
import argparse, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from watermarklab.common.attack import AttackConfig, apply_attack
from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary
from watermarklab.methods.proposal_qh_dwt_hess import ProposalQHDWTHess
from watermarklab.methods.side_info_codec import pack_side_info, seal_side_info, open_side_info, SideInfoAuthError

WMS = {"W1": "wm.png", "W2": "Cc.logo.circle.png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", default="Girl,airplane,tiffany")
    ap.add_argument("--watermarks", default="W1,W2")
    ap.add_argument("--secret", default="owner-secret-K")
    ap.add_argument("--output", default="results/side_info_report.csv")
    a = ap.parse_args()
    rows = []
    m = ProposalQHDWTHess()
    for wn in a.watermarks.split(","):
        wm = load_watermark_binary(ROOT / "data" / "watermark" / WMS[wn], size=64)
        for hn in a.hosts.split(","):
            host = load_host_rgb(ROOT / "data" / "host" / f"{hn}.bmp")
            marked, key = m.embed(host, wm)
            sealed = seal_side_info(key, a.secret)
            key2 = open_side_info(sealed, a.secret)
            tests = [marked, apply_attack(marked, AttackConfig("jpeg50", "jpeg", {"quality": 50}))]
            same = all(np.array_equal(m.extract(t, key, host_rgb=None), m.extract(t, key2, host_rgb=None)) for t in tests)
            try:
                open_side_info(sealed, a.secret + "x"); wrong = False
            except SideInfoAuthError:
                wrong = True
            bad = bytearray(sealed); bad[len(bad) // 2] ^= 1
            try:
                open_side_info(bytes(bad), a.secret); tamper = False
            except SideInfoAuthError:
                tamper = True
            rows.append(dict(host=hn, watermark=wn, legacy_pickle_bytes=len(pickle.dumps(key)),
                             packed_bytes=len(pack_side_info(key)), sealed_bytes=len(sealed),
                             extraction_identical=same, wrong_key_rejected=wrong, tamper_rejected=tamper))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    out = ROOT / a.output; out.parent.mkdir(parents=True, exist_ok=True); d.to_csv(out, index=False)
    print(d.drop(columns=["host"]).groupby("watermark").mean(numeric_only=False).to_string())


if __name__ == "__main__":
    main()
