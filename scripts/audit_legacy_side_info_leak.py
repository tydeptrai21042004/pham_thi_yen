"""Audit of the FIRST-SUBMISSION (semi-blind) proposal: does the side information
alone reveal the watermark?

For each host: embed with the legacy ``proposal`` method, then extract with its
key (flags + H positions + stored watermark detail bands) from
  (a) the marked image, (b) the UNMARKED host, (c) an UNRELATED host,
  (d) the marked image with a wrong private key.
NC close to 1 in (b)/(c) means the key file carries the watermark (Reviewer 4,
comment 7).  The blind proposal is run on the same cases for contrast.

  python scripts/audit_legacy_side_info_leak.py --max-images 3
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary  # noqa: E402
from watermarklab.common.metrics import ber, nc  # noqa: E402
from watermarklab.methods.proposal_qh_dwt_hess import ProposalQHDWTHess  # noqa: E402
from watermarklab.methods.proposal_blind_hess import ProposalBlindHess  # noqa: E402

HOSTS = ["Girl", "airplane", "athens", "baboon", "butfly", "house", "manhatan",
         "milkdrop", "pepper", "safari", "sailboat", "tiffany"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--output", default="results/legacy_side_info_audit.csv")
    a = ap.parse_args()
    hosts = HOSTS[: a.max_images]
    rows = []
    for i, hn in enumerate(hosts):
        host = load_host_rgb(ROOT / "data" / "host" / f"{hn}.bmp")
        other = load_host_rgb(ROOT / "data" / "host" / f"{HOSTS[(i + 1) % len(HOSTS)]}.bmp")
        wm64 = load_watermark_binary(ROOT / "data" / "watermark" / "wm.png", size=64)
        wm32 = load_watermark_binary(ROOT / "data" / "watermark" / "wm.png", size=32)
        legacy = ProposalQHDWTHess(params={"repeat": None, "dwt_mode": "pywt"})
        marked, key = legacy.embed(host, wm64)
        wrong = replace(key, params=replace(key.params, private_key="WRONG-KEY"))
        blind = ProposalBlindHess()
        bmarked, bkey = blind.embed(host, wm32)
        for scen, limg, lkey, bimg, bk in [
            ("marked image, correct key", marked, key, bmarked, bkey),
            ("UNMARKED host, correct key", host, key, host, bkey),
            ("UNRELATED host, correct key", other, key, other, bkey),
            ("marked image, WRONG key", marked, wrong, bmarked, replace(bkey, secret="WRONG-KEY")),
        ]:
            lw = legacy.extract(limg, lkey, host_rgb=None)
            bw = blind.extract(bimg, bk)
            rows.append(dict(image=hn, scenario=scen, legacy_nc=nc(wm64, lw), legacy_ber=ber(wm64, lw),
                             blind_nc=nc(wm32, bw), blind_ber=ber(wm32, bw)))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby("scenario")[["legacy_nc", "legacy_ber", "blind_nc", "blind_ber"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
