"""Frozen-protocol, resumable experiments for the revised blind proposal.
Run with --help. Never mixes reviewer45 and additional rotate-back attacks.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binom, beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from watermarklab.common.attack import AttackConfig, apply_attack, reviewer45_attack_suite, reviewer45_family
from watermarklab.common.io_utils import load_host_rgb, list_image_files
from watermarklab.common.metrics import ber, nc, ncc, psnr, ssim, _ssim
from watermarklab.methods.proposal_blind_hess import BlindHessParams, ProposalBlindHess, BlindHessKey, PSNR_PRESETS, luma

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


# Public deterministic experiment key; never a recommendation for deployed security.
EXPERIMENT_KEY = "c9e48ec98501eb9cc1a58ede27aa8bd79"
ABLATIONS = {
    "full": {}, "h22_only": {"mode": "h22"}, "qdir_only": {"mode": "qdir"},
    "all_4_subbands": {"subbands": ("LL", "LH", "HL", "HH")},
    "equal_step_weight": {"ll_step_ratio": 1., "ll_weight": 1.},
    "hard_vote": {"soft_decoding": False}, "no_resync": {"resync": False},
    "no_arnold": {"arnold_iter": 0}, "no_repetition": {"repeat_limit": 1},
    "no_fa": {"ll_step_ratio": .5, "T": 150., "ll_weight": 2.},
}
# The named baseline adapters accept actual 4096-bit binary watermarks.
# Search bounds are explicit; unattainable matches are labelled, not fabricated.
BASELINES = {
    "guo2017_dwt_qr_fa": ("lambda_strength", .05, 100.),
    "hess_nha2023": ("quantization_step", .5, 500.),
    "su2016_contourlet_hess": ("quantization_step", .5, 500.),
    "qwt_qsvd_zhang2022_blind": ("delta", .05, 500.),
    "zhu2021_iwt_svd_adapted": ("delta", .1, 500.),
    "dwt_wht_svd_2024": ("lambda_value", .0001, .9),
    "dwt_hd_svd_2025": ("lambda_value", .0001, .9),
}
def host_paths(max_images=None):
    paths = [ROOT / "data/host" / (n + ".bmp") for n in TEST_HOSTS]
    return paths[:max_images] if max_images else paths

def train_paths(max_train=None):
    paths = list_image_files(ROOT / "data/host_train")
    return paths[:max_train] if max_train else paths

def load_wm(name, size):
    """Explicit nearest-neighbor binary resizing; do not weaken frozen legacy loader."""
    with Image.open(ROOT / "data/watermark" / WATERMARKS[name]) as im:
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im.convert("RGBA"))
        a = np.asarray(bg.convert("L").resize((size, size), Image.Resampling.NEAREST))
    return np.where(a >= 127, 255, 0).astype(np.uint8)

def load_host(path, size=512):
    h = load_host_rgb(path)
    if size != 512:
        h = np.asarray(Image.fromarray(h).resize((size, size), Image.Resampling.BICUBIC))
    return h

def repetition(size, n, params):
    r = len(params.subbands) * (size // 8)**2 // (n*n)
    return min(r, params.repeat_limit) if params.repeat_limit is not None else r

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)

def write_csv(path, df):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)

def family(name):
    return "rotate_back" if name.startswith("rotate_back") else reviewer45_family(name)

def _params(obj):
    obj = dict(obj)
    obj.pop("effective_q", None)
    return BlindHessParams.from_dict(obj)

def make_method(method, params, strength=None):
    if method == "proposal_blind":
        return ProposalBlindHess(_params(params), secret=EXPERIMENT_KEY)
    from watermarklab.methods import build_methods
    m = build_methods([method])[method]
    setattr(m, BASELINES[method][0], float(strength))
    return m

def calibrate(factory, target, hosts, wms, lo, hi, grid=9, refine=12):
    """Minimize train-only absolute PSNR error; retain measured support and trace.
    Does not assume globally monotone PSNR. Refines around the best grid point.
    """
    measured = {}
    def evaluate(x):
        x = float(x)
        if x not in measured:
            vals = [psnr(h, factory(x).embed(h, w)[0]) for h in hosts for w in wms]
            measured[x] = float(np.mean(vals))
        return abs(measured[x] - target)
    for x in np.geomspace(lo, hi, grid):
        evaluate(x)
    for _ in range(refine):
        xs = sorted(measured)
        best = min(xs, key=lambda x: (abs(measured[x]-target), x))
        i = xs.index(best)
        neighbors = []
        if i: neighbors.append(math.sqrt(xs[i-1]*best))
        if i+1 < len(xs): neighbors.append(math.sqrt(best*xs[i+1]))
        for x in neighbors: evaluate(x)
    best = min(measured, key=lambda x: (abs(measured[x]-target), x))
    if not np.isfinite(measured[best]): raise ValueError("No finite training PSNR for calibration range")
    return dict(strength=best, train_psnr=measured[best], target_psnr=target,
                train_error=abs(measured[best]-target),
                trace=[dict(strength=x, train_psnr=measured[x]) for x in sorted(measured)])

def tune_q(params, target_psnr, wm_size=32, host_size=512, max_train=None, grid=9, refine=12):
    hosts = [load_host(p, host_size) for p in train_paths(max_train)]
    wms = [load_wm(w, wm_size) for w in WATERMARKS]
    return calibrate(lambda q: ProposalBlindHess(replace(params, q=q), secret=EXPERIMENT_KEY),
                     target_psnr, hosts, wms, .1, 1600., grid, refine)

def threshold_errors(n, pfa=1e-6):
    k = int(binom.ppf(pfa, n, .5))
    while k >= 0 and binom.cdf(k, n, .5) > pfa:
        k -= 1
    return k

def _evaluate_job(job):
    p = _params(job["params"])
    h = load_host(Path(job["host"]), job["host_size"])
    w = load_wm(job["watermark"], job["wm_size"])
    m = make_method(job["method"], job["params"], job.get("strength"))
    t = time.perf_counter()
    marked, key = m.embed(h, w)
    embed_s = time.perf_counter()-t
    if job["method"] == "proposal_blind":
        # Verify actual decoder contract: no auxiliary stats or original host.
        key = BlindHessKey(key.secret, key.watermark_shape, key.params)
    base = {k: job[k] for k in ("variant", "method", "host_size", "wm_size", "watermark",
                                 "target_psnr", "train_psnr", "match_status", "protocol")}
    base.update(detection_type=("semi-blind" if job["method"] in {"dwt_wht_svd_2024","dwt_hd_svd_2025"} else "blind"),
                image=Path(job["host"]).stem, psnr=psnr(h, marked), y_psnr=psnr(luma(h), luma(marked)),
                ssim=ssim(h, marked), embed_s=embed_s,
                repetition=repetition(job["host_size"], job["wm_size"], p) if job["method"]=="proposal_blind" else None)
    rows = []
    for attack in [None]+job["attacks"]:
        att = marked if attack is None else apply_attack(marked, attack)
        t = time.perf_counter()
        out = m.extract(att, key)  # all selected adapters use the supplied key, not original host
        elapsed = time.perf_counter()-t
        info = getattr(m, "last_extract_info", {})
        rows.append(dict(base, attack="no_attack" if attack is None else attack.name,
                         family="clean" if attack is None else family(attack.name),
                         ber=ber(w,out), nc=nc(w,out), ncc=ncc(w,out),
                         extract_s=elapsed, searched=bool(info.get("searched", False)),
                         transform=info.get("transform", "identity"), sync_trials=info.get("trials", 0),
                         z=info.get("z"), z_identity=info.get("z_identity")))
    return rows

def _security_job(job):
    p = _params(job["params"])
    h = load_host(Path(job["host"]))
    other = load_host(Path(job["other"]))
    w = load_wm(job["watermark"], job["wm_size"])
    m = ProposalBlindHess(p, secret=EXPERIMENT_KEY)
    marked, k = m.embed(h,w)
    k = BlindHessKey(k.secret,k.watermark_shape,k.params)
    secret = hashlib.sha256(("wrong-key|" + str(job["trial"])+"|"+Path(job["host"]).stem+"|"+job["watermark"]).encode()).hexdigest()[:32]
    case = job["scenario"]
    img = h if case=="unmarked" else other if case=="unrelated" else marked
    if case=="wrong_key": k = replace(k,secret=secret)
    # Evaluate both identity-only statistic and actual deployed resync behavior.
    z0 = m.detection_z(img,k)
    result = []
    for policy in ("identity", "resync"):
        kk = replace(k,params=replace(p,resync=(policy=="resync")))
        t = time.perf_counter()
        out = m.extract(img,kk)
        info = m.last_extract_info
        z = info.get("z",z0)
        errors = int(round(ber(w,out)*w.size))
        result.append(dict(image=Path(job["host"]).stem,watermark=job["watermark"],
                           scenario=case,trial=job["trial"],policy=policy,ber=errors/w.size,
                           nc=nc(w,out),ncc=ncc(w,out),z_identity=z0,z=z,
                           searched=bool(info.get("searched",False)),extract_s=time.perf_counter()-t,
                           errors=errors, reference_detected=errors<=threshold_errors(w.size),
                           blind_detected=z>=job["z_threshold"],z_threshold=job["z_threshold"]))
    return result

def _cached_task(task):
    fn, job, file = task
    file = Path(file)
    if file.is_file():
        return json.loads(file.read_text())
    rows = fn(job)
    write_json(file, rows)
    return rows

def pool_jobs(fn, jobs, workers, directory, signature):
    tasks = []
    for j in jobs:
        file = directory / (digest([signature,j])+".json")
        tasks.append((fn,j,str(file)))
    if workers <= 1:
        return [r for t in tasks for r in _cached_task(t)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return [r for rs in ex.map(_cached_task,tasks) for r in rs]

def summarize(df, keys):
    att = df[df.attack!="no_attack"]
    clean = df[df.attack=="no_attack"]
    ag = att.groupby(keys,dropna=False).agg(attacks=("attack","size"),ber=("ber","mean"),
             nc=("nc","mean"),ncc=("ncc","mean"),attacked_extract_s=("extract_s","mean")).reset_index()
    cl = clean.groupby(keys,dropna=False).agg(psnr=("psnr","mean"),y_psnr=("y_psnr","mean"),
             ssim=("ssim","mean"),clean_nc=("nc","mean"),clean_ber=("ber","mean"),
             clean_ber_max=("ber","max"),embed_s=("embed_s","mean"),clean_extract_s=("extract_s","mean")).reset_index()
    return cl.merge(ag,on=keys,how="left")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stages",default="main,ablation,sweep,capacity,security,host_sizes,comparison")
    ap.add_argument("--preset",default="psnr40",choices=sorted(PSNR_PRESETS))
    ap.add_argument("--params-file",type=Path,help="Frozen optimize_blind_fa.py JSON; required unless --allow-preset")
    ap.add_argument("--allow-preset",action="store_true",help="Explicit non-FA/pilot run")
    ap.add_argument("--max-images",type=int)
    ap.add_argument("--max-train",type=int)
    ap.add_argument("--max-attacks",type=int,help="Pilot only; do not report as reviewer45")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--wrong-keys",type=int,default=100)
    ap.add_argument("--z-threshold",type=float,default=2.5,help="Prespecified illustrative threshold; empirically report FPR")
    ap.add_argument("--match-tolerance",type=float,default=.5)
    ap.add_argument("--baselines",default=",".join(BASELINES))
    ap.add_argument("--comparison-targets",default="40,42,44")
    ap.add_argument("--output",default="results/blind_revision")
    a=ap.parse_args()
    if not (a.max_images or a.max_train or a.max_attacks) and _ssim is None:
        ap.error("Install scikit-image for publication runs; fallback SSIM is pilot-only")
    if a.workers<1 or a.wrong_keys<0 or a.match_tolerance<=0: ap.error("Invalid worker/trial/tolerance argument")
    if not a.params_file and not a.allow_preset: ap.error("Supply --params-file or explicitly use --allow-preset")
    stages=a.stages.split(",")
    allowed={"main","ablation","sweep","capacity","security","host_sizes","comparison"}
    if not set(stages)<=allowed: ap.error("Unknown stage")
    out=ROOT/a.output
    out.mkdir(parents=True,exist_ok=True)
    target=float(a.preset.removeprefix("psnr"))
    if a.params_file:
        frozen=json.loads(a.params_file.read_text())
        if frozen.get("experiment_key")!=EXPERIMENT_KEY: ap.error("FA file uses a different experiment key; rerun patched optimizer")
        if abs(float(frozen["target_psnr"])-target)>1e-6: ap.error("FA target and preset differ")
        if not frozen.get("feasible",False): ap.error("FA failed PSNR tolerance; inspect calibration before running")
        base=replace(_params(frozen["params"]),resync=True)
        if frozen.get("pilot") and not (a.max_images or a.max_train or a.max_attacks): ap.error("Pilot FA must not be used for full runs")
    else: base=BlindHessParams(preset=a.preset)
    hs=host_paths(a.max_images)
    tr=train_paths(a.max_train)
    if len(train_paths())!=9: raise RuntimeError("Expected 9 training images")
    if not all(p.is_file() for p in hs+tr): raise FileNotFoundError("Missing split image")
    inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in hs+tr+[ROOT/"data/watermark"/v for v in WATERMARKS.values()]}
    # Bind checkpoint validity to sources, split and all options.
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"src/watermarklab").rglob("*.py"))}
    sources["runner"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.params_file and frozen.get("training_hashes") != {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tr}:
        ap.error("FA training split/content differs from current calibration split")
    signature=digest([asdict(base),inputs,sources,a.max_attacks,a.match_tolerance, np.__version__, pd.__version__, bool(_ssim)])
    manifest=dict(signature=signature,params=asdict(base),target_psnr=target,experiment_key=EXPERIMENT_KEY,
                  parameter_source=str(a.params_file or "preset"),inputs=inputs,sources=sources,ssim_backend="skimage" if _ssim else "fallback_pilot_only",
                  options=vars(a),pilot=bool(a.max_images or a.max_train or a.max_attacks or not a.params_file))
    write_json(out/"manifest.json",manifest)
    common=reviewer45_attack_suite(False)
    if a.max_attacks: common=common[:a.max_attacks]
    caldir=out/"calibration"
    def get_cal(method,p,t,n,size):
        token=digest([signature,method,asdict(p),t,n,size])
        path=caldir/(token+".json")
        if path.exists(): return json.loads(path.read_text())
        if method=="proposal_blind":
            c=tune_q(p,t,n,size,a.max_train)
        else:
            _,lo,hi=BASELINES[method]
            c=calibrate(lambda x:make_method(method,asdict(p),x),t,[load_host(h,size) for h in tr],
                        [load_wm(w,n) for w in WATERMARKS],lo,hi)
        c.update(method=method,host_size=size,wm_size=n,params=asdict(p),
                 match_status="matched" if c["train_error"]<=a.match_tolerance else "unmatched")
        write_json(path,c)
        return c
    def jobs_for(variant,p,t=target,n=32,size=512,attacks=common,method="proposal_blind",protocol="reviewer45",cal=None):
        c=cal if cal is not None else get_cal(method,p,t,n,size)
        if method=="proposal_blind": p=replace(p,q=c["strength"])
        return [dict(variant=variant,method=method,params=asdict(p),strength=c["strength"],
                     target_psnr=t,train_psnr=c["train_psnr"],match_status=c["match_status"],
                     host_size=size,wm_size=n,watermark=w,host=str(h),attacks=attacks,
                     protocol=("reviewer45_pilot" if a.max_attacks and protocol=="reviewer45" else protocol)) for h in hs for w in WATERMARKS]
    # Freeze the exact final operating q for FA; presets are independently calibrated.
    if a.params_file:
        c0=dict(strength=base.step(),train_psnr=float(frozen["train_psnr"]),
                match_status="matched" if abs(float(frozen["train_psnr"])-target)<=a.match_tolerance else "unmatched")
    else: c0=get_cal("proposal_blind",base,target,32,512)
    base=replace(base,q=c0["strength"])
    for stage in stages:
        print("===== "+stage+" =====",flush=True)
        jobs=[]
        if stage=="main":
            jobs=jobs_for("full",base,cal=c0)+jobs_for("full",base,attacks=ROTATE_BACK,protocol="rotate_back",cal=c0)
        elif stage=="ablation":
            for name,over in ABLATIONS.items():
                p=replace(base,**over)
                # Only decoder-only changes reuse q; all embedding changes recalibrated.
                c=c0 if name in {"full","hard_vote","no_resync"} else None
                jobs+=jobs_for(name,p,cal=c)
        elif stage=="sweep":
            for t in (38.,40.,42.,44.,46.): jobs+=jobs_for("psnr"+str(int(t)),base,t=t,cal=c0 if t==target else None)
        elif stage=="capacity":
            for n in (16,24,32,48,64): jobs+=jobs_for("wm"+str(n),base,n=n,cal=c0 if n==32 else None)
        elif stage=="host_sizes":
            invalid=[]
            for size in (256,512,1024):
                for n in (32,64,128):
                    if repetition(size,n,base)<1:
                        invalid.append(dict(host_size=size,wm_size=n,status="capacity_exceeded"))
                    else: jobs+=jobs_for("host"+str(size)+"_wm"+str(n),base,n=n,size=size,cal=c0 if (size,n)==(512,32) else None)
            write_csv(out/"blind_host_sizes_invalid.csv",pd.DataFrame(invalid,columns=["host_size","wm_size","status"]))
        elif stage=="comparison":
            for t in map(float,a.comparison_targets.split(",")):
                for method in ["proposal_blind"]+a.baselines.split(","):
                    if method!="proposal_blind" and method not in BASELINES: ap.error("Unknown baseline "+method)
                    jobs+=jobs_for(method,base,t=t,n=64,method=method)
        elif stage=="security":
            if len(hs)<2 and not a.max_images: raise ValueError("Unrelated host requires at least two hosts")
            for i,h in enumerate(hs):
                other=host_paths()[ (TEST_HOSTS.index(h.stem)+1)%len(TEST_HOSTS)]
                for w in WATERMARKS:
                    for scenario,trial in [("correct_key",0),("unmarked",0),("unrelated",0)]+[("wrong_key",i) for i in range(a.wrong_keys)]:
                        jobs.append(dict(params=asdict(base),host=str(h),other=str(other),watermark=w,wm_size=32,scenario=scenario,trial=trial,z_threshold=a.z_threshold))
            df=pd.DataFrame(pool_jobs(_security_job,jobs,a.workers,out/"checkpoints"/stage,signature))
            write_csv(out/"blind_security_per_trial.csv",df)
            s=df.groupby(["watermark","scenario","policy"]).agg(trials=("ber","size"),ber=("ber","mean"),nc=("nc","mean"),
                    z_mean=("z","mean"),reference_detected=("reference_detected","sum"),blind_detected=("blind_detected","sum")).reset_index()
            for col in ("reference_detected","blind_detected"):
                s[col+"_rate"]=s[col]/s.trials
                s[col+"_upper95"]=[1. if k==n else beta.ppf(.95,k+1,n-k) for k,n in zip(s[col],s.trials)]
            s["ideal_ber_threshold"]=threshold_errors(1024)/1024
            s["z_threshold"]=a.z_threshold
            write_csv(out/"blind_security_summary.csv",s)
            continue
        df=pd.DataFrame(pool_jobs(_evaluate_job,jobs,a.workers,out/"checkpoints"/stage,signature))
        write_csv(out/f"blind_{stage}_per_image.csv",df)
        keys=["protocol","method","variant","host_size","wm_size","watermark","target_psnr","train_psnr","match_status"]
        summary=summarize(df,keys)
        # Actual test PSNR is disclosed; no test-driven adjustment.
        summary["test_psnr_error"]=(summary.psnr-summary.target_psnr).abs()
        summary["test_within_tolerance"]=summary.test_psnr_error<=a.match_tolerance
        summary["eligible_matched_comparison"]=(summary.match_status=="matched") & summary.test_within_tolerance
        write_csv(out/f"blind_{stage}_summary.csv",summary)
        if stage=="comparison":
            prop=summary[summary.method=="proposal_blind"]
            pairs=summary[summary.method!="proposal_blind"].merge(
                prop[["target_psnr","watermark","psnr","nc","ber","eligible_matched_comparison"]],
                on=["target_psnr","watermark"],suffixes=("","_proposal"))
            pairs["actual_psnr_gap"]=(pairs.psnr-pairs.psnr_proposal).abs()
            pairs["eligible_pair"]=(pairs.eligible_matched_comparison & pairs.eligible_matched_comparison_proposal
                                    & (pairs.actual_psnr_gap<=a.match_tolerance))
            pairs["proposal_minus_baseline_nc"]=pairs.nc_proposal-pairs.nc
            pairs["proposal_minus_baseline_ber"]=pairs.ber_proposal-pairs.ber
            write_csv(out/"blind_comparison_matched_pairs.csv",pairs)

        att=df[df.attack!="no_attack"]
        write_csv(out/f"blind_{stage}_per_attack.csv",att.groupby(keys+["family","attack"],dropna=False)[["ber","nc","ncc","extract_s"]].mean().reset_index())
        write_csv(out/f"blind_{stage}_per_family.csv",att.groupby(keys+["family"],dropna=False)[["ber","nc","ncc","extract_s"]].mean().reset_index())
        runtime=df.assign(runtime_type=np.where(df.attack=="no_attack","clean",np.where(df.searched,"attacked_search","attacked_no_search")))
        write_csv(out/f"blind_{stage}_runtime.csv",runtime.groupby(keys+["runtime_type"],dropna=False).extract_s.agg(["count","mean","median","std"]).reset_index())

if __name__=="__main__":
    main()
