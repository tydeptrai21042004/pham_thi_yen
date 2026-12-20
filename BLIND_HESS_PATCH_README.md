# Blind Hess experiment correction patch

Overlay these files at the root of **pham_thi_yen-main(3).zip** (overwrite matching paths). Do not use the old semi-blind experiment scripts to produce revised blind results. No datasets or generated metrics are included. The legacy method's algorithm is unchanged; its OpenCV import is now lazy.

## Install and verify

Linux/WSL/Kaggle terminal:
```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tests/test_blind_experiment_pipeline.py
python -m pytest -q tests/test_proposal_blind_hess.py
```

Use Python 3.10+ and Pillow with JPEG2000 support. Full manuscript runs require scikit-image (the local fallback SSIM is pilot-only). No GPU is necessary. Parallel workers are CPU processes; choose according to available CPU/RAM, particularly at 1024x1024. Do not run concurrent processes writing the same output directory.

## Pilot (not publication results)

```bash
python scripts/optimize_blind_fa.py --pop 1 --iters 0 --max-train 1 --output results/pilot/params.json
python scripts/run_blind_revision_experiments.py --params-file results/pilot/params.json --max-images 1 --max-train 1 --max-attacks 1 --stages main,comparison --baselines guo2017_dwt_qr_fa --comparison-targets 40 --output results/pilot/evidence
```

## Full experimental protocol

1. Optimize once on all 9 training images, W1 and W2, resized explicitly to 32x32 using nearest-neighbor. This never changes the strict legacy 64x64 loader. FA uses identity-only extraction during training, weighted BER over the declared training attacks, train-only q calibration and a penalty for candidates outside 0.5 dB. The selected parameters and training hashes are frozen, and resync is restored for final tests. A failed PSNR calibration is rejected.
```bash
python scripts/optimize_blind_fa.py --target-psnr 40 --pop 10 --iters 10 --workers 4 --output results/blind_frozen/params.json
```
2. Use the exact same params.json for separate workstreams. If running independent Kaggle sessions, upload the repository with patch applied and frozen JSON to each session and use unique output folders. You can rerun the same command with the same directory to reuse completed host-watermark checkpoints; security checkpoint granularity is one trial. Optimizer and calibration are not resumable within an individual evaluation.
```bash
python scripts/run_blind_revision_experiments.py --params-file results/blind_frozen/params.json --stages main --workers 4 --output results/blind_main
python scripts/run_blind_revision_experiments.py --params-file results/blind_frozen/params.json --stages ablation,sweep,capacity,host_sizes --workers 4 --output results/blind_sensitivity
python scripts/run_blind_revision_experiments.py --params-file results/blind_frozen/params.json --stages comparison --comparison-targets 40,42,44 --workers 4 --output results/blind_comparison
python scripts/run_blind_revision_experiments.py --params-file results/blind_frozen/params.json --stages security --wrong-keys 100 --workers 4 --output results/blind_security
```
Default baseline comparison has seven baselines plus proposal, 64x64 actual binary payload, all 12 test images, both W1/W2, 45 attacks at each target. This is expensive; use --comparison-targets 40 to complete one operating point first. --baselines accepts a comma-separated subset. Security resync search is expensive on unmarked and wrong-key images; keep checkpoint folder when resuming.

## Design and outputs

- Main: 12 hosts x 2 watermarks x (45 attacks + clean), separately 5 rotate-back attacks + clean. Do not combine the two summaries or double count clean trials.
- Ablation: full, H-only, Q-only, all four bands, equal step/weight, hard vote, no resync, no Arnold, one repetition, no FA. Both watermarks. Recalibrate embedding-changing variants, except full operating point (frozen q); decoder-only variants retain q. No-FA uses default shape parameters and calibrated q, not the older leaking method. No-repetition can fail the PSNR target; retain and label it rather than force a match.
- Sweep: target 38, 40, 42, 44, 46 dB; calibration on training data, both watermarks. Actual PSNR may differ on held-out data.
- Capacity: 16,24,32,48,64 sides, all 45 attacks, both watermarks. Host-size study: 256,512,1024 sides with 32,64,128 watermark sides; invalid combinations go to blind_host_sizes_invalid.csv. Host resizing is explicit bicubic from the original 512 images, watermark nearest-neighbor. These are resized images, not native-resolution datasets.
- Matched PSNR: explicit train-only search over native strength parameters with trace and measured error. No tuning on test data; test PSNR need not equal target. Use blind_comparison_matched_pairs.csv and ONLY eligible_pair=true for matched-PSNR conclusions. Unmatched results remain visible, not silently dropped. All comparison methods accept 4096-bit payload; semi-blind adapters retain their own required key information and are not represented as blind. Calibration bounds are explicit in BASELINES; a method might not attain a particular target. No promise of a match at all targets.
- Security: 24 correct + 24 unmarked + 24 unrelated + 2400 wrong-key trials, each evaluated identity-only and with resync. Logs identity and search-max z separately. Prespecified z=2.5 is an empirical operating point, NOT a proven false alarm threshold. The binomial reference-verification cutoff is 435/1024 for independent fair bits at 1e-6; search and bit dependence invalidate direct extrapolation of that theoretical bound. Empirical rates and descriptive one-sided binomial upper bounds are exported; trials share hosts and should not be treated as independent proof of a security guarantee. The experimental key is public and deterministic; the current algorithm still uses truncated RNG seeds and does not establish cryptographic key-space security.
- Runtime: embedding, clean extraction, attacked no-search and attacked search; process timing includes concurrent CPU resource effects. Use --workers 1 on the same machine for defensible runtime comparison, in a fresh output folder.
- CSVs: blind_STAGE_per_image.csv, _summary.csv, _per_attack.csv, _per_family.csv, _runtime.csv. Security has per-trial and summary. Comparison also has paired PSNR eligibility. Calibrations JSON and manifest with input hashes and code hashes. Checkpoint cache is not a publication table. Missing or undefined NC/NCC remains NaN, not replaced with 1.
- Default reference protocol is 45 attacks. --max-attacks, --max-train, --max-images and --allow-preset are pilot settings. Use separate folders. Manifest identifies pilots.

## Scope

This patch covers the requested experiment pipeline; it does not redesign the watermark algorithm, add MS-COCO/WAVES, or rewrite LaTeX. No finished full-dataset experimental results are supplied. The current repository has no guaranteed 128x128 full payload on a 512x512 host. It is invalid at default three subbands. Do not transfer numbers from the legacy semi-blind manuscript.

## Local verification

The built-in unittest suite passed all four test groups, including seven real baseline embed/extract smoke checks. A minimal FA and main runner pilot completed. Full required dependencies (pytest, OpenCV, PyWavelets, scikit-image) were unavailable in the execution environment; the pilot used the documented SSIM fallback, not publication SSIM. Full experiment runs must be performed in your configured environment.
