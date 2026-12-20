# Final proposal for the conditionally accepted revision (minimal change)

**Principle:** the published method is kept unchanged: DWT–Hessenberg, Q/H dual branch, BSS + MSE selection, flags, Firefly parameters (0.4485, 0.0921, 9.7565, 0.7807), semi-blind extraction. Embedding and extraction results are **bit-identical** to the original code. Only the implementation (speed) and the storage of the side information (size, protection) change.

Base repository: `pham_thi_yen-main` (it matches the manuscript text; see Section 6).

---

## 1. What changed in the code

| File | Change | Effect on results |
|---|---|---|
| `src/watermarklab/methods/fast_hessenberg.py` (new) | Calls the same LAPACK routines as `scipy.linalg.hessenberg` (`dgehrd` + `dorghr`, identity balancing) without SciPy's per-call checks; caches repeated decompositions of the same block | Bit-identical (0/24,000 mismatches on 4×4, 8×8, 16×16 blocks) |
| `proposal_qh_dwt_hess.py` | (a) import `hessenberg` from `fast_hessenberg`; (b) cached identity for Givens matrices; (c) `x.mean()` instead of `np.mean(x)` (same NumPy reduction); (d) exact pruning in the Givens angle search | Bit-identical (12 hosts × W1, W2, clean + 5 attacks) |
| `src/watermarklab/methods/side_info_codec.py` (new) | Compact lossless side-information format + AES-256-GCM sealing with a scrypt-derived key | Extraction bit-identical with the decrypted key |
| `scripts/verify_fast_proposal_equivalence.py` (new) | Re-runs the bit-identity check (SciPy vs fast path) | — |
| `scripts/runtime_comparison.py` (new) | Same-machine, single-thread timing of all methods (Reviewer 1) | — |
| `scripts/side_info_report.py` (new) | Side-information size, wrong-key and tamper rejection | — |
| `tests/test_fast_hessenberg_and_side_info.py` (new) | Unit tests for the above | — |

**Why the Givens pruning is exact.** The trial loss is L = m + w·√MSE + w₂·e with m, w√MSE, w₂e ≥ 0. Floating-point rounding is monotone, so fl(m + w₂e) > L_best implies L > L_best. That angle can never become the new best, so its MSE is not computed. The selected angles are unchanged.

---

## 2. Verification (this machine, 2 workers in parallel)

| Check | Result |
|---|---|
| Watermarked image identical (12 hosts × W1, W2) | 24/24 |
| Flags F and H positions identical | 24/24 |
| Extracted watermark identical (clean, JPEG-50, Gaussian 0.003, median 3×3, rotation 10°, hist. eq.) | 24/24 |
| Mean embedding time | 9.43 s → **3.94 s** (2.4× faster) |
| Mean extraction time | 0.342 s → **0.144 s** (2.4× faster) |

On Kaggle (the paper's 24.72 s) expect about 10 s for embedding. Re-measure there with `scripts/runtime_comparison.py --scipy-reference` and report the measured values.

## 3. Runtime comparison (Reviewer 1): single thread, Tiffany, this machine

| Method | Embedding (s) | Extraction (s) |
|---|---|---|
| abodena2022_lwt_dct_hess | 0.162 | 0.072 |
| su2016_contourlet_hess | 0.106 | 0.091 |
| kumar2021 | 0.021 | 0.013 |
| guo2017_dwt_qr_fa | 0.096 | 0.094 |
| gaata2022_dwt_hess_fwa | 0.532 | 0.407 |
| dwt_hd_svd_2025 | 0.017 | 0.008 |
| hess_nha2023 | 0.458 | 0.440 |
| roy2018_dwt_svd | 0.030 | 0.016 |
| dwt_wht_svd_2024 | 0.029 | 0.018 |
| qwt_qsvd_zhang2022_blind | 0.276 | 0.197 |
| qwt_qsvd_zhang2022_semiblind | 0.277 | 0.129 |
| zhu2021_iwt_svd_adapted | 0.345 | 0.184 |
| **Proposal (optimised, identical output)** | **3.614** | **0.123** |
| Proposal (original SciPy path) | 7.699 | 0.290 |

Suggested wording: *"Embedding is the most expensive step because each block evaluates a Givens search and four stress tests for every candidate; it is performed once, offline, by the owner. Extraction (0.12 s) is comparable to the baselines."*

## 4. Side information (Reviewer 1 security, Reviewer 4 #7)

| | Size |
|---|---|
| Legacy Python key object (pickle) | ≈ 648 KB |
| Size reported in manuscript | 133.8 KiB (W1) / 136.3 KiB (W2) |
| Packed (flags 2 bits, H position 1 bit, metadata JSON + zlib) | **≈ 6.7 KB** |
| Sealed (AES-256-GCM, scrypt key) | **≈ 6.7 KB** |

Wrong secret → rejected. One modified byte → rejected. Extraction with the decrypted key is bit-identical.

---

## 5. Manuscript edits (minimal), per comment

**AE.** Submit a clean manuscript, a version with tracked changes, and a point-by-point response letter.

**R1: key space.** Replace the first paragraph of Section 4.x *Security analysis* with:

> Watermark placement depends on the secret key $K$ through SHA-256-based block scheduling, and on the Arnold iteration number $k$. For the $32\times32$ payload the Arnold map has period 24, so $k$ contributes at most $\log_2 24\approx 4.6$ bits. The key space is therefore $|\mathcal{K}| = 2^{\ell_K}\times 24$, where $\ell_K$ is the entropy of $K$ in bits; with a 128-bit key this is $\approx 2^{132.6}$, beyond exhaustive search. The 256-bit SHA-256 digest length is not itself the key space.

**R1 / R4 #13: running time.** Replace Table 17 with the Section 3 table above, re-measured on Kaggle, and add the wording above. Add one sentence: *"The implementation calls the LAPACK Hessenberg routines directly and prunes Givens angles that cannot improve the selection criterion; outputs are bit-identical to the reference implementation."*

**R4 #7: auxiliary data.** Replace the second paragraph of *Security analysis* with:

> The extraction uses the side information $\mathcal S$ (mode flags, $H$-position indices, repetition metadata and the watermark detail sub-bands). $\mathcal S$ is packed losslessly (2 bits per flag, 1 bit per $H$ position) to about 6.7 KB, instead of 133.8 KiB, and is stored encrypted and authenticated with AES-256-GCM under a key derived from $K$ by scrypt. Without $K$, $\mathcal S$ cannot be read, and any modification is detected and rejected. Because $\mathcal S$ is derived during embedding, it must be protected like the secret key.

Keep your existing limitation paragraph (unmarked/unrelated-host NC). It is honest and correct.

**R4 #1–3: parameters and notation.** Add a parameter table:

| Symbol | Meaning | Value |
|---|---|---|
| $\tau_Q, m_Q$ | Q-domain threshold, margin | 0.4485, 0.0921 |
| $q_H, m_H$ | H-domain quantization step, margin | 9.7565, 0.7807 |
| $\mathcal G$ | Givens row pairs (1-based) | (1,3), (2,4), (1,2) |
| $\theta$ grid | coarse / fine angle grid | (values from `ProposalParams`) |
| BSS tests | exact, rounded, ±0.25 drift | 4 |
| $\lambda_{BSS},\lambda_{MSE}$, $\mathrm{MSE}_{\max}$ | selection weights, cap | (values from `ProposalParams`) |
| $R$ | repetition factor | 16 (64×64 wm), 4 (128×128 wm) |
| $\beta_0,\gamma,\alpha$, population, iterations | FA | 1, 1, 0.01, 10, 10 |

Use $n\times n$ in the NC/BER formulas (Eqs. NC, BER). Rename the attack count to $N_a$ (not $K$), the H target to $t_w$ (not $\alpha$), and the firefly population to $N_f$ (not $n$/$m$). In the Givens set write $\mathcal{G}=\{(1,3),(2,4),(1,2)\}$ and add: *"rotations of rows (2,3) are excluded because they leave $q_{2,2}^2+q_{3,2}^2$ unchanged."* This matches the code.

**R4 #4: PSNR.** Add:

> The watermark modifies only $Y$. After $Y'C_rC_b\rightarrow RGB$ conversion every RGB channel changes, so PSNR is computed over the three RGB channels of the delivered image. For completeness, the $Y$-channel PSNR is also reported.

(Add a Y-PSNR column to Table 1. `scripts/side_info_report.py` does not compute it; use `psnr` on the Y channels.)

**R4 #8.** Algorithm 2 input: *"Watermarked/attacked image $I^*$, side information $\mathcal S=\{F, \text{H-position indices}, \text{metadata}\}$, secret key $K$."*

**R4 #9: clean NC < 1 in Table 2.** Add:

> For a $256\times256$ host, the four sub-bands give $4\times32\times32=4096$ blocks, while a $128\times128$ watermark gives a $64\times64=4096$-bit payload. Repetition is therefore 1 and majority voting cannot correct blocks that are skipped or perturbed by rounding (NC 0.9439). For $512\times512$ hosts the repetition is 16 for $64\times64$ watermarks (NC = 1) and 4 for $128\times128$ watermarks (NC 0.998).

**R4 #10: recent baselines.** Add `dwt_hd_svd_2025` and `dwt_wht_svd_2024` (already in the repo) to Tables 7–9.

**R4 #11: capacity.** *"The maximum payload is one bit per $4\times4$ block: 16,384 bits for a $512\times512$ host. Larger payloads reduce the repetition factor, trading robustness for capacity (Table 2)."*

**R4 #12: ablation.** *"BSS-based and MSE-based selection give similar NC (0.9550 vs 0.9527) because both prefer low-distortion candidates with a decision margin. The main gains come from dual-domain embedding (Q only 0.8393, H only 0.6117) and structured repetition (0.8010 without)."*

**R4 #14: colour watermark.** *"A colour watermark can be embedded as binarized colour planes (e.g. 3×32×32 bits within the 16,384-bit capacity) at the cost of a lower repetition factor; this is left for future work."*

**R4 #5, #15.** Enlarge Figs. 2–3 and fix the table placement and formatting.

---

## 6. Comparison of the two repositories (proposal only)

| | `pham_thi_yen-main` | `DWT-Hessenberg-main` |
|---|---|---|
| H candidates for 4×4 | fixed $\{h_{22}, h_{21}\}$ (as in the manuscript) | strongest diagonal + strongest sub-diagonal element per block (also $h_{11}, h_{32}, h_{33}, h_{43}, h_{44}$) |
| Givens pairs searched | (1,3), (2,4), (1,2); (2,3) skipped | same set; the code comment mislabels the excluded pair |
| OpenCV import | lazy | module level |
| Output on Tiffany / Airplane | PSNR 52.468 / 51.901 | 52.440 / 51.892 (1,286 / 1,032 flags differ) |

**Action needed:** neither repository reproduces Table 1 exactly (manuscript: Tiffany 52.6936, Airplane 52.0852). Before submitting, regenerate Tables 1–12 with this repository (`pham_thi_yen-main` + these changes), so that the text ($P_H=\{h_{22},h_{21}\}$), the code and the numbers agree. Or identify the exact code version that produced the current tables. The speed-up does not change any output, so the regenerated tables are what this code gives.

---

## 7. Apply and check

```bash
# copy files/ into the repository root (same paths), then
pip install -r requirements.txt cryptography
python -m pytest -q tests/test_fast_hessenberg_and_side_info.py
python scripts/verify_fast_proposal_equivalence.py          # must end with: ALL BIT-IDENTICAL: True
python scripts/runtime_comparison.py --scipy-reference      # timing table for the response letter
python scripts/side_info_report.py                          # side-information size / protection table
```

To switch back to the original SciPy path at any time: `WATERMARKLAB_SCIPY_HESSENBERG=1`.
