"""One-command evidence for the revised blind proposal (proposal_blind).

Stages (comma-separated --stages):
  main      reviewer45 attacks + rotate-back variants, all test hosts, W1/W2
  ablation  single-domain, all-4-bands, equal steps/weights, hard vote, no resync
            (each re-tuned on data/host_train to the same PSNR)
  sweep     PSNR presets psnr38..psnr46
  capacity  watermark sizes 16,24,32,48,64
  security  unmarked hosts, 100 wrong keys, unrelated hosts, z statistic
Outputs CSV files in --output.  Example:

  python scripts/run_blind_revision_experiments.py --stages main,security --workers 4
  python scripts/run_blind_revision_experiments.py --max-images 2 --stages main   # smoke
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermarklab.common.attack import AttackConfig, apply_attack, reviewer45_attack_suite, reviewer45_family  # noqa: E402
from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary, list_image_files  # noqa: E402
from watermarklab.common.metrics import ber, nc, ncc, psnr, ssim  # noqa: E402
from watermarklab.methods.proposal_blind_hess import BlindHessParams, ProposalBlindHess, PSNR_PRESETS  # noqa: E402

TEST_HOSTS = ["Girl", "airplane", "athens", "baboon", "butfly", "house", "manhatan",
              "milkdrop", "pepper", "safari", "sailboat", "tiffany"]
WATERMARKS = {"W1": "wm.png", "W2": "Cc.logo.circle.png"}
ROTATE_BACK = [AttackConfig(f"rotate_back_{a}deg", "rotation_back", {"degrees": float(a)}) for a in (5, 10, 15, 30, 45)]
TRAIN_ATTACKS = [
    AttackConfig("jpeg_q70", "jpeg", {"quality": 70}), AttackConfig("jpeg_q50", "jpeg", {"quality": 50}),
    AttackConfig("jp2_10", "jpeg2000", {"quality_layer": 10.0}),
    AttackConfig("gauss_0p001", "gaussian_noise_var", {"variance": 0.001, "seed": 7}),
    AttackConfig("sp_0p05", "salt_pepper", {"amount": 0.05, "seed": 7}),
    AttackConfig("speckle_0p005", "speckle_noise", {"variance": 0.005, "seed": 7}),
    AttackConfig("median3", "median_filter", {"size": 3}), AttackConfig("avg3", "average_filter", {"size": 3}),
    AttackConfig("blur1", "gaussian_blur", {"radius": 1.0}), AttackConfig("histeq", "hist_equalization", {}),
    AttackConfig("sharpen", "unsharp_mask", {"radius": 1.0, "percent": 150, "threshold": 0}),
    AttackConfig("resize0p5", "resize", {"factor": 0.5}),
    AttackConfig("rotback5", "rotation_back", {"degrees": 5.0}),
]


def family(name: str) -> str:
    if name.startswith("rotate_back"):
        return "geometry (rotate back)"
    try:
        return reviewer45_family(name)
    except KeyError:
        return "other"


def host_paths(max_images):
    hs = [ROOT / "data" / "host" / f"{h}.bmp" for h in TEST_HOSTS]
    return hs[: max_images] if max_images else hs


def tune_q(params: BlindHessParams, target_psnr: float, wm_size=32) -> float:
    """Bisection on q so the mean RGB PSNR on data/host_train equals target."""
    train = list_image_files(ROOT / "data" / "host_train")
    hosts = [load_host_rgb(p) for p in train]
    wm = load_watermark_binary(ROOT / "data" / "watermark" / "wm.png", size=wm_size)
    lo, hi = 0.5, 800.0
    for _ in range(22):
        mid = math.sqrt(lo * hi)
        m = ProposalBlindHess(replace(params, q=mid))
        mean_psnr = float(np.mean([psnr(h, m.embed(h, wm)[0]) for h in hosts]))
        lo, hi = (mid, hi) if mean_psnr > target_psnr else (lo, mid)
    return math.sqrt(lo * hi)


def _run_host(args):
    variant, params_dict, host_path, wm_name, wm_size, attacks = args
    params = BlindHessParams.from_dict(params_dict)
    host = load_host_rgb(host_path)
    wm = load_watermark_binary(ROOT / "data" / "watermark" / WATERMARKS[wm_name], size=wm_size)
    m = ProposalBlindHess(params)
    t0 = time.perf_counter(); marked, key = m.embed(host, wm); t_emb = time.perf_counter() - t0
    t0 = time.perf_counter(); clean = m.extract(marked, key); t_ext = time.perf_counter() - t0
    base = dict(variant=variant, image=host_path.stem, watermark=wm_name, wm_size=wm_size,
                psnr=psnr(host, marked), ssim=ssim(host, marked), embed_s=t_emb)
    rows = [dict(base, attack="no_attack", family="clean", ber=ber(wm, clean), nc=nc(wm, clean),
                 ncc=ncc(wm, clean), extract_s=t_ext, resync="identity")]
    for a in attacks:
        att = apply_attack(marked, a)
        t0 = time.perf_counter(); out = m.extract(att, key); te = time.perf_counter() - t0
        rows.append(dict(base, attack=a.name, family=family(a.name), ber=ber(wm, out), nc=nc(wm, out),
                         ncc=ncc(wm, out), extract_s=te, resync=str(m.last_extract_info.get("transform", "identity"))))
    return rows


def _pool_map(fn, jobs, workers):
    if workers <= 1:
        return [r for j in jobs for r in fn(j)]
    with ProcessPoolExecutor(workers) as ex:
        return [r for rs in ex.map(fn, jobs) for r in rs]


def _summarise(df: pd.DataFrame, keys) -> pd.DataFrame:
    att = df[df.attack != "no_attack"]
    s = att.groupby(keys).agg(ber=("ber", "mean"), nc=("nc", "mean"), ncc=("ncc", "mean")).reset_index()
    clean = df[df.attack == "no_attack"].groupby(keys).agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                                                           clean_ber_max=("ber", "max"), embed_s=("embed_s", "mean")).reset_index()
    return s.merge(clean, on=keys)


def stage_main(a, out):
    attacks = reviewer45_attack_suite(False) + ROTATE_BACK
    params = BlindHessParams(preset=a.preset).__dict__
    jobs = [("main", params, h, w, 32, attacks) for h in host_paths(a.max_images) for w in WATERMARKS]
    df = pd.DataFrame(_pool_map(_run_host, jobs, a.workers))
    df.to_csv(out / "blind_main_per_image.csv", index=False)
    df.groupby(["watermark", "family", "attack"], sort=False)[["ber", "nc", "ncc"]].mean().to_csv(out / "blind_main_per_attack.csv")
    df[df.attack != "no_attack"].groupby(["watermark", "family"])[["ber", "nc", "ncc"]].mean().to_csv(out / "blind_main_per_family.csv")
    _summarise(df, ["watermark"]).to_csv(out / "blind_main_summary.csv", index=False)
    print(_summarise(df, ["watermark"]).round(4).to_string(index=False))


ABLATIONS = {
    "full": {},
    "h22_only": {"mode": "h22"},
    "qdir_only": {"mode": "qdir"},
    "all_4_subbands": {"subbands": ("LL", "LH", "HL", "HH")},
    "equal_step_weight": {"ll_step_ratio": 1.0, "ll_weight": 1.0},
    "hard_vote": {"soft_decoding": False},
    "no_resync": {"resync": False},
}


def stage_ablation(a, out):
    attacks = reviewer45_attack_suite(False)
    target = float(a.preset.replace("psnr", ""))
    jobs, qs = [], {}
    for name, over in ABLATIONS.items():
        p = BlindHessParams(**over)
        if name != "full" and "resync" not in over and "soft_decoding" not in over:
            q = tune_q(p, target)
        else:
            q = BlindHessParams(preset=a.preset).step()
        qs[name] = q
        pd_ = replace(p, q=q).__dict__
        jobs += [(name, pd_, h, "W1", 32, attacks) for h in host_paths(a.max_images)]
    json.dump(qs, open(out / "blind_ablation_q.json", "w"), indent=1)
    df = pd.DataFrame(_pool_map(_run_host, jobs, a.workers))
    df.to_csv(out / "blind_ablation_per_image.csv", index=False)
    s = _summarise(df, ["variant"])
    fam = df[df.attack != "no_attack"].pivot_table(index="variant", columns="family", values="ber", aggfunc="mean")
    s.merge(fam.reset_index(), on="variant").to_csv(out / "blind_ablation_summary.csv", index=False)
    print(s.round(4).to_string(index=False))


def stage_sweep(a, out):
    attacks = reviewer45_attack_suite(False)
    jobs = [(pr, BlindHessParams(preset=pr).__dict__, h, "W1", 32, attacks)
            for pr in PSNR_PRESETS for h in host_paths(a.max_images)]
    df = pd.DataFrame(_pool_map(_run_host, jobs, a.workers))
    df.to_csv(out / "blind_psnr_sweep_per_image.csv", index=False)
    s = _summarise(df, ["variant"]); s.to_csv(out / "blind_psnr_sweep_summary.csv", index=False)
    print(s.round(4).to_string(index=False))


def stage_capacity(a, out):
    attacks = [x for x in reviewer45_attack_suite(False) if reviewer45_family(x.name) != "geometry"]
    jobs = [(f"wm{n}", BlindHessParams(preset=a.preset).__dict__, h, "W1", n, attacks)
            for n in (16, 24, 32, 48, 64) for h in host_paths(a.max_images)]
    df = pd.DataFrame(_pool_map(_run_host, jobs, a.workers))
    df.to_csv(out / "blind_capacity_per_image.csv", index=False)
    s = _summarise(df, ["variant", "wm_size"]); s.to_csv(out / "blind_capacity_summary.csv", index=False)
    print(s.round(4).to_string(index=False))


def stage_security(a, out):
    rows = []
    paths = host_paths(a.max_images)
    for i, hp in enumerate(paths):
        host = load_host_rgb(hp)
        other = load_host_rgb(paths[(i + 1) % len(paths)])
        for wn, wf in WATERMARKS.items():
            wm = load_watermark_binary(ROOT / "data" / "watermark" / wf, size=32)
            m = ProposalBlindHess(BlindHessParams(preset=a.preset))
            marked, key = m.embed(host, wm)
            for scen, img, k in [("correct key, marked", marked, key), ("unmarked host", host, key),
                                 ("unrelated host", other, key)] + \
                                [(f"wrong key", marked, replace(key, secret=f"wrong-{j}")) for j in range(a.wrong_keys)]:
                out_w = m.extract(img, k)
                rows.append(dict(image=hp.stem, watermark=wn, scenario=scen, ber=ber(wm, out_w), nc=nc(wm, out_w),
                                 z=m.detection_z(img, k)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "blind_security_per_trial.csv", index=False)
    L = 32 * 32
    # BER threshold with false-alarm <= 1e-6 under H0 (BER ~ Binomial(L, 0.5)/L)
    from scipy.stats import binom
    k_thr = int(binom.ppf(1e-6, L, 0.5))
    s = df.groupby(["watermark", "scenario"]).agg(trials=("ber", "size"), ber_mean=("ber", "mean"), ber_min=("ber", "min"),
                                                  nc_mean=("nc", "mean"), z_mean=("z", "mean"), z_max=("z", "max"),
                                                  detected=("ber", lambda b: int(np.sum(b * L <= k_thr)))).reset_index()
    s["ber_threshold_pfa_1e-6"] = k_thr / L
    s.to_csv(out / "blind_security_summary.csv", index=False)
    print(s.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="main,ablation,sweep,capacity,security")
    ap.add_argument("--preset", default="psnr40", choices=sorted(PSNR_PRESETS))
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--wrong-keys", type=int, default=100)
    ap.add_argument("--output", default="results/blind_revision")
    a = ap.parse_args()
    out = ROOT / a.output if not Path(a.output).is_absolute() else Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    for st in [s.strip() for s in a.stages.split(",") if s.strip()]:
        print(f"===== stage {st} =====", flush=True)
        {"main": stage_main, "ablation": stage_ablation, "sweep": stage_sweep,
         "capacity": stage_capacity, "security": stage_security}[st](a, out)


if __name__ == "__main__":
    main()
