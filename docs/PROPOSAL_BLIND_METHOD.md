# Revised proposal: Blind Adaptive Dual-Domain DWT–Hessenberg Watermarking

Method id: `proposal_blind` (code: `src/watermarklab/methods/proposal_blind_hess.py`).
The first-submission semi-blind method stays available as `proposal` only to reproduce old tables and the leakage audit.

## 1. Why the method changed

| Problem in the first submission | Evidence | Fix |
|---|---|---|
| Side information leaks the watermark (Reviewer 4, #7) | Unmarked host gives NC = 1 with the stored key (`scripts/audit_legacy_side_info_leak.py`) | Blind scheme: key = secret string + public parameters only (0 bytes of side information) |
| Givens pairs (1,3), (1,2), (2,3) do not work | Implicit-Q theorem; measured decode success 19 %, 16 %, 0 % | Only the (2,4) direction is used, in closed form |
| PSNR ≈ 52 dB came from the uint8 YCrCb round trip, not the watermark | Round trip alone: Airplane 52.10 dB, Safari 67.11 dB | ΔY added equally to R, G, B (exact, no colour conversion loss) |
| BSS barely predicts survival (Spearman 0.06 / 0.01) | Manuscript Table 13 | BSS removed; dithered QIM gives a fixed decision margin |
| 25 s embedding (Reviewer 4, #13; Reviewer 1) | Givens grid + BSS per block | Closed form, vectorised: ≈ 0.015–0.03 s |
| Geometric attacks without correction | Block grid desynchronised | Blind self-resynchronisation (Section 5) |

## 2. Closed-form Hessenberg quantities (Lemma 1)

For a 4×4 DWT block A, Householder Hessenberg decomposition A = Q H Qᵀ always gives Q e₁ = e₁. Let v = (a₂₁, a₃₁, a₄₁)ᵀ and r = ‖v‖. Then

- h₁₁ = a₁₁, |h₂₁| = r
- second column of Q: q₂ = [0, v/r]ᵀ (up to sign)
- φ_Q = q₂₂² + q₃₂² = (a₂₁² + a₃₁²)/r² = cos²β, with β = atan2(a₄₁, √(a₂₁² + a₃₁²))
- h₂₂ = q₂ᵀ A q₂

(Verified against `scipy.linalg.hessenberg` to 1e-8 in `tests/test_proposal_blind_hess.py`.)

**Lemma 2 (valid Q-domain modification).** A rotated factor Q′ = GQ is recovered by the decoder only if G e₁ = e₁ (implicit-Q theorem). Rotations involving row 1 therefore fail. A rotation in rows (2,3) leaves q₂₂² + q₃₂² unchanged, so it cannot embed. Only the (2,4) direction, i.e. the angle β, is usable.

## 3. Embedding

1. Y = 0.299R + 0.587G + 0.114B (float); one-level orthonormal Haar DWT; LL, LH, HL split into 4×4 blocks (12 288 blocks for 512×512; HH is not used).
2. Payload: binary watermark n×n → Arnold scrambling (10 iterations) → XOR with a keyed PN sequence. Each bit is repeated over R = ⌊12 288/n²⌋ keyed blocks (R = 12 for 32×32).
3. **Mode rule (Lemma 3).** Q-domain if r < T, otherwise H-domain:
   - H-domain: quantize h₂₂ with keyed dithered QIM, A ← A + δ q₂q₂ᵀ. Since q₂ has a zero first entry, v (and r) are unchanged and h₂₂ changes by exactly δ.
   - Q-domain: quantize β with keyed dithered QIM, rotating v while keeping ‖v‖ = r.
   Neither update changes r, so the decoder recomputes every mode itself: **no flags**.
4. Step sizes: H step Δ_H = g_b·q; Q angular step Δ_β = min(g_b·q/r, π/4); g_LL = 0.5, g_LH = g_HL = 1.
5. ΔY = IDWT(modified) − Y is added to R, G and B; round to uint8.

Dithered QIM (Chen & Wornell, IEEE T-IT 2001): codebook for bit b = {d·Δ + bΔ/2 + kΔ}, move x to the nearest point.

## 4. Extraction (blind)

For each block, compute r, h₂₂, β from the received image; mode from r; soft score s = cos(2π(x − dΔ)/Δ) (+1 → bit 0, −1 → bit 1). Per payload bit, accumulate Σ w_b s with LL weight 2 (others 1); bit = 1 if the sum < 0; XOR the PN sequence; inverse Arnold.

**Detection statistic.** z = mean_k |S_k| / mean_k √(Σ w²/π). For an unmarked or misaligned image the terms are zero-mean, so z ≈ 1; for an aligned marked image z ≈ 4.

## 5. Blind self-resynchronisation

If z(identity) < 1.2, the decoder searches inverse geometric maps and keeps the most confident one: rotation (±50°, 1° then 0.1°), magnification (0.4–2.6, three refinement levels), shear (±0.2, origin- and centre-anchored), translation (±12 px). Search stops early once z ≥ 2.5. No template is embedded and nothing is stored; only the key holder can compute z. Cost ≈ 1–7 s, only for desynchronised images; ≈ 0.01 s otherwise.

## 6. Parameters

| Symbol | Meaning | Value |
|---|---|---|
| q | global quantization step | preset `psnr40` = 135.45 (tuned on `data/host_train` to mean RGB PSNR 40 dB) |
| T | mode threshold on \|h₂₁\| | 150 |
| g_LL | LL step ratio | 0.5 |
| w_LL | LL decoder weight | 2 |
| sub-bands | embedding bands | LL, LH, HL |
| n | watermark side | 32 (main), 16–64 capacity study |
| Arnold iterations | scrambling | 10 |
| z threshold / stop | resync trigger / early stop | 1.2 / 2.5 |

Presets: psnr38 = 177.31, psnr40 = 135.45, psnr42 = 101.94, psnr44 = 74.35, psnr46 = 53.37. The Firefly Algorithm (`scripts/optimize_blind_fa.py`) tunes (g_LL, T, w_LL); for each firefly q is set by bisection so the PSNR constraint holds exactly.

## 7. Security

- Key space: secret K (use ≥ 128 bits of entropy) × Arnold period (24 for 32×32). The keyed block permutation, PN sequence and dithers are all derived from SHA-256(K).
- Measured: unmarked host BER ≈ 0.47–0.50, wrong keys BER ≈ 0.49–0.51, z ≈ 1.0 (marked ≈ 4.0).
- Decision threshold: BER ≤ 0.426 for 1024 bits gives false-alarm probability ≤ 10⁻⁶ (binomial).

## 8. Results so far (32×32 payload, true RGB PSNR ≈ 40 dB)

12 hosts, attacks that keep alignment (rotate-back protocol): W1 BER 0.048 / NC 0.952; at 42 dB: W1 0.064, W2 0.064 (semi-blind first submission: 0.059 / 0.076, but leaking). Clean extraction exact.

Geometric attacks with resync (12 hosts, W1): rotation 5–45° BER 0.020–0.044; translation (5,5), (10,0) 0.000; shear 0.10 0.003; JPEG2000 + rotation 10° 0.057. Repo attack suite on Tiffany: rotation 5° 0.004, 45° 0.027.

Known limits: Gaussian noise var ≥ 0.005 (BER ≈ 0.12+), 5×5 average/median filtering (≈ 0.13–0.16), crop-resize keep 0.5 (≈ 0.24–0.5; keep 0.7: 0.07–0.10, keep 0.9: ≈ 0.01), 64×64 payload (BER ≈ 0.19–0.22).

Ablation (1-host smoke, reviewer45): full 0.059; all 4 sub-bands 0.074; equal step/weight 0.093; Q only 0.091; H only 0.094; hard vote 0.175; no resync 0.164.

Run the full evidence: `python scripts/run_blind_revision_experiments.py --workers 4` (12 hosts, W1/W2).

## 9. Reviewer mapping

| Comment | Answer |
|---|---|
| AE / R1 point-by-point | Clean manuscript + response letter |
| R1 key space, runtime comparison | Section 7; timing columns in all result CSVs |
| R4 #1–3 parameters, symbols | Section 6 table; n×n used consistently |
| R4 #4 PSNR | ΔY added to RGB; report RGB and Y PSNR |
| R4 #5–6 novelty | Lemmas 1–3, blind mode rule, sub-band allocation + soft decoding, blind resync |
| R4 #7 auxiliary data | 0 bytes; legacy leak shown by the audit script |
| R4 #8 F missing | No flags exist |
| R4 #9 clean NC ≠ 1 | Clean BER = 0 for 16×16–32×32 |
| R4 #10 recent baselines | Add 2024–2025 HD methods at matched PSNR |
| R4 #11, #14 capacity / colour | Capacity stage (16–64); colour watermark = future work or small demo |
| R4 #12 ablation | `--stages ablation` (each variant re-tuned to the same PSNR) |
| R4 #13 time | Embedding ≈ 0.02 s |

## 10. How to run

```bash
pip install -r requirements.txt
python main.py --methods proposal_blind --watermark-size 32 --attack-preset reviewer45 --output results/blind
python scripts/run_blind_revision_experiments.py --workers 4
python scripts/optimize_blind_fa.py --target-psnr 40 --workers 4
python scripts/audit_legacy_side_info_leak.py --max-images 3
python -m pytest -q tests/test_proposal_blind_hess.py
```

Note: a stale package copy exists at the repo root (`watermarklab/`). Always run through `main.py`/the scripts (they put `src/` first) or set `PYTHONPATH=src`; consider deleting the root copy.
