"""Blind adaptive dual-domain DWT-Hessenberg watermarking (revised proposal).

This module replaces the semi-blind ``proposal_qh_dwt_hess`` scheme for the
revised manuscript.  It needs NO side information: the extractor receives only
the (possibly attacked) RGB image and the secret key.

Summary (see docs/PROPOSAL_BLIND_METHOD.md for the derivations)
-----------------------------------------------------------------
1. Y = 0.299 R + 0.587 G + 0.114 B (float).  One-level orthonormal Haar DWT.
   LL, LH, HL sub-bands are split into non-overlapping 4x4 blocks A.
2. Closed-form Hessenberg quantities of each block (Householder HD, Q e1 = e1):
       v   = A[1:,0],  r = ||v|| = |h21|
       q2  = [0, v/r]  (second column of Q)
       phi = q22^2 + q32^2 = cos^2(beta),  beta = atan2(v[2], hypot(v[0], v[1]))
       h22 = q2^T A q2
3. Mode (decoder-recomputable, no flags):  Q-domain if r < T, else H-domain.
       H-domain update  A <- A + d * q2 q2^T     -> h22 += d, v unchanged
       Q-domain update  rotate v to new beta     -> ||v|| unchanged
   Both updates keep r, so the decoder reproduces every mode decision exactly.
4. Keyed-dither binary QIM on h22 (H) or beta (Q); per-sub-band step
   (LL step = ll_step_ratio * q).  Each payload bit is repeated over R keyed
   blocks; decoding sums soft scores cos(2 pi (x - d)/step) with LL weight.
5. Payload = Arnold-scrambled watermark XOR keyed PN sequence.
6. Blind self-synchronisation: the normalised decoding confidence z is ~1 for a
   misaligned/unmarked image and >> 1 when aligned; if z < threshold the
   extractor searches inverse rotations, scalings, shears and translations
   and keeps the most confident candidate (no template, no side information).

Only the embedding of the luminance changes the image: dY is added equally to
R, G and B, which changes Y by exactly dY and leaves Cb/Cr untouched (no lossy
uint8 YCrCb round trip).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import time
from typing import Any

import numpy as np
from PIL import Image

BLOCK = 4
EPS = 1e-12
BAND_NAMES = ("LL", "LH", "HL", "HH")

# q presets: tuned on the nine training hosts (data/host_train) so that the mean
# RGB PSNR equals the target, for ll_step_ratio=0.5, T=150, ll_weight=2, 32x32 payload.
PSNR_PRESETS = {
    "psnr38": 177.3131,
    "psnr40": 135.4546,
    "psnr42": 101.9440,
    "psnr44": 74.3463,
    "psnr46": 53.3738,
}


# =====================================================================
# Parameters and key
# =====================================================================
@dataclass
class BlindHessParams:
    preset: str = "psnr40"
    q: float | None = None              # overrides preset when given
    T: float = 150.0                    # mode threshold on |h21|
    ll_step_ratio: float = 0.5          # LL step = ratio * q
    ll_weight: float = 2.0              # decoder weight of LL soft scores
    subbands: tuple[str, ...] = ("LL", "LH", "HL")
    mode: str = "adaptive"              # adaptive | h22 | qdir   (h22/qdir = ablations)
    soft_decoding: bool = True          # False = hard majority vote (ablation)
    beta_step_cap: float = float(np.pi / 4)
    arnold_iter: int = 10
    repeat_limit: int | None = None  # fixed public limit for repetition ablation
    resync: bool = True
    resync_z_threshold: float = 1.2     # null (unmarked / misaligned) z ~ 1.0
    resync_z_stop: float = 2.5          # early stop once clearly aligned
    rot_range: float = 50.0
    shift_range: int = 12
    scale_min: float = 0.4
    scale_max: float = 2.6
    shear_max: float = 0.2

    def step(self) -> float:
        if self.q is not None:
            return float(self.q)
        if self.preset not in PSNR_PRESETS:
            raise ValueError(f"Unknown preset {self.preset!r}; choose from {sorted(PSNR_PRESETS)} or set q")
        return PSNR_PRESETS[self.preset]

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BlindHessParams":
        data = dict(data or {})
        if "subbands" in data and not isinstance(data["subbands"], tuple):
            data["subbands"] = tuple(str(s).strip().upper() for s in
                                     (data["subbands"].split(",") if isinstance(data["subbands"], str) else data["subbands"]))
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise KeyError(f"Unknown BlindHessParams fields: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_q"] = self.step()
        return d


@dataclass
class BlindHessKey:
    """Secret key + public algorithm parameters.  Contains NO host- or
    watermark-dependent data (the scheme is blind)."""
    secret: str
    watermark_shape: tuple[int, int]
    params: BlindHessParams
    stats: dict[str, Any] = field(default_factory=dict)


# =====================================================================
# Small helpers
# =====================================================================
def keyed_rng(secret: str, tag: str) -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(f"{secret}|{tag}".encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed)


def arnold(w: np.ndarray, iterations: int, inverse: bool = False) -> np.ndarray:
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        return w.copy()                    # non-square payloads: PN XOR + keyed placement only
    n = w.shape[0]
    x, y = np.indices(w.shape)
    s, t = ((2 * x - y) % n, (-x + y) % n) if inverse else ((x + y) % n, (x + 2 * y) % n)
    out = w.copy()
    for _ in range(int(iterations)):
        m = np.zeros_like(out)
        m[s, t] = out[x, y]
        out = m
    return out


def luma(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def apply_luma_change(rgb: np.ndarray, dY: np.ndarray) -> np.ndarray:
    out = np.asarray(rgb, dtype=np.float64).copy()
    h, w = dY.shape
    out[:h, :w, :] += dY[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def to_bits01(wm: np.ndarray) -> np.ndarray:
    a = np.asarray(wm)
    if a.dtype == bool:
        return a.astype(np.uint8)
    return (a > (127 if a.max() > 1 else 0)).astype(np.uint8)


# Orthonormal Haar (identical to pywt.dwt2(x, 'haar') up to the band naming)
def haar_dwt2(x):
    a, b = x[0::2, 0::2], x[0::2, 1::2]
    c, d = x[1::2, 0::2], x[1::2, 1::2]
    return {"LL": (a + b + c + d) / 2, "LH": (a + b - c - d) / 2,
            "HL": (a - b + c - d) / 2, "HH": (a - b - c + d) / 2}


def haar_idwt2(bands):
    LL, LH, HL, HH = bands["LL"], bands["LH"], bands["HL"], bands["HH"]
    h, w = LL.shape
    x = np.empty((2 * h, 2 * w))
    x[0::2, 0::2] = (LL + LH + HL + HH) / 2
    x[0::2, 1::2] = (LL + LH - HL - HH) / 2
    x[1::2, 0::2] = (LL - LH + HL - HH) / 2
    x[1::2, 1::2] = (LL - LH - HL + HH) / 2
    return x


def _usable(shape):
    h, w = shape[:2]
    return (h // (2 * BLOCK)) * 2 * BLOCK, (w // (2 * BLOCK)) * 2 * BLOCK


def image_to_blocks(Y: np.ndarray):
    """Return blocks (N,4,4) over all four sub-bands, band index per block, bands, crop size."""
    H, W = _usable(Y.shape)
    bands = haar_dwt2(Y[:H, :W])
    out, bid = [], []
    for k, name in enumerate(BAND_NAMES):
        B = bands[name]
        h, w = B.shape
        out.append(B.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 4, 4))
        bid.append(np.full((h // 4) * (w // 4), k))
    return np.concatenate(out), np.concatenate(bid), bands, (H, W)


def blocks_to_image(blocks: np.ndarray, bands_shape) -> np.ndarray:
    h, w = bands_shape
    n = (h // 4) * (w // 4)
    bands = {}
    for k, name in enumerate(BAND_NAMES):
        bl = blocks[k * n:(k + 1) * n]
        bands[name] = bl.reshape(h // 4, w // 4, 4, 4).transpose(0, 2, 1, 3).reshape(h, w)
    return haar_idwt2(bands)


# =====================================================================
# Closed-form Hessenberg quantities (Lemma 1)
# =====================================================================
def hessenberg_features(A: np.ndarray):
    """For blocks A (N,4,4): r=|h21|, phi_Q, h22, v, beta (Householder convention)."""
    v = A[:, 1:, 0]
    r2 = np.sum(v * v, axis=1) + EPS
    r = np.sqrt(r2)
    phi = (v[:, 0] ** 2 + v[:, 1] ** 2) / r2
    h22 = np.einsum("ni,nij,nj->n", v, A[:, 1:, 1:], v) / r2
    beta = np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))
    return r, phi, h22, v, beta


# =====================================================================
# Dithered QIM
# =====================================================================
def _qim_target(x, bit, step, dither, lo=-np.inf, hi=np.inf):
    step = np.broadcast_to(np.asarray(step, float), x.shape)
    off = dither * step + bit * step / 2
    k = np.round((x - off) / step)
    c = off[:, None] + (k[:, None] + np.array([-2, -1, 0, 1, 2])) * step[:, None]
    c = np.where((c < lo) | (c > hi), np.nan, c)
    dist = np.abs(c - x[:, None])
    bad = np.all(np.isnan(dist), axis=1)
    dist[bad] = 0.0
    c[bad] = x[bad, None]
    return c[np.arange(len(x)), np.nanargmin(dist, axis=1)]


def _soft(x, step, dither):
    return np.cos(2 * np.pi * (x - dither * step) / step)   # +1 -> bit 0, -1 -> bit 1


# =====================================================================
# Core embed / soft-decode
# =====================================================================
class _Layout:
    def __init__(self, band_id, P, secret, params: BlindHessParams):
        sel = [BAND_NAMES.index(s) for s in params.subbands]
        elig = np.flatnonzero(np.isin(band_id, sel))
        perm = keyed_rng(secret, "blocks").permutation(elig)
        self.R = len(perm) // P
        if self.R < 1:
            raise ValueError(f"Capacity exceeded: {P} payload bits but only {len(perm)} blocks in {params.subbands}")
        if params.repeat_limit is not None:
            if params.repeat_limit < 1:
                raise ValueError("repeat_limit must be positive")
            self.R = min(self.R, params.repeat_limit)
        self.pos = perm[: self.R * P]
        self.bit_index = np.arange(len(self.pos)) % P
        self.band = band_id[self.pos]
        n = len(self.pos)
        self.d_h = keyed_rng(secret, "dither-h22").random(n)
        self.d_q = keyed_rng(secret, "dither-beta").random(n)


def _steps(params: BlindHessParams, band, r):
    q = params.step()
    g = np.where(band == 0, params.ll_step_ratio, 1.0)
    step_h = q * g
    step_b = np.minimum(q * g / np.maximum(r, 1e-6), params.beta_step_cap)
    return step_h, step_b


def _modes(params: BlindHessParams, r):
    if params.mode == "adaptive":
        return r < params.T                      # True -> Q-domain (beta)
    if params.mode == "qdir":
        return np.ones_like(r, dtype=bool)
    if params.mode == "h22":
        return np.zeros_like(r, dtype=bool)
    raise ValueError(f"Unknown mode {params.mode!r}")


def embed_core(host_rgb, payload_bits, secret, params: BlindHessParams):
    Y = luma(host_rgb)
    blocks, band_id, bands, (H, W) = image_to_blocks(Y)
    P = payload_bits.size
    lay = _Layout(band_id, P, secret, params)
    b = payload_bits.ravel()[lay.bit_index]
    A = blocks[lay.pos].copy()
    r, _, h22, v, beta = hessenberg_features(A)
    step_h, step_b = _steps(params, lay.band, r)
    isQ = _modes(params, r)
    q2 = np.zeros((len(A), 4))
    q2[:, 1:] = v / r[:, None]
    # H-domain: h22 -> target, A += d q2 q2^T  (v, hence r and q2, unchanged)
    iH = ~isQ
    t = _qim_target(h22[iH], b[iH], step_h[iH], lay.d_h[iH])
    A[iH] += (t - h22[iH])[:, None, None] * q2[iH, :, None] * q2[iH, None, :]
    # Q-domain: beta -> target, rotate v keeping ||v||
    if isQ.any():
        tb = _qim_target(beta[isQ], b[isQ], step_b[isQ], lay.d_q[isQ], lo=-np.pi / 2 + 1e-3, hi=np.pi / 2 - 1e-3)
        vq, rq = v[isQ], r[isQ]
        rho = np.maximum(np.hypot(vq[:, 0], vq[:, 1]), 1e-9)
        sc = rq * np.cos(tb) / rho
        A[isQ, 1:, 0] = np.stack([vq[:, 0] * sc, vq[:, 1] * sc, rq * np.sin(tb)], axis=1)
    out = blocks.copy()
    out[lay.pos] = A
    dY = blocks_to_image(out, bands["LL"].shape) - Y[:H, :W]
    stats = dict(blocks_used=int(len(A)), repetition=int(lay.R), q_domain_fraction=float(isQ.mean()),
                 subbands=list(params.subbands), effective_q=params.step())
    return apply_luma_change(host_rgb, dY), stats


def soft_scores(img_rgb, P, secret, params: BlindHessParams):
    """Per-payload-bit accumulated soft score and its null-normalisation."""
    Y = luma(img_rgb)
    blocks, band_id, _, _ = image_to_blocks(Y)
    lay = _Layout(band_id, P, secret, params)
    A = blocks[lay.pos]
    r, _, h22, _, beta = hessenberg_features(A)
    step_h, step_b = _steps(params, lay.band, r)
    isQ = _modes(params, r)
    s = np.where(isQ, _soft(beta, step_b, lay.d_q), _soft(h22, step_h, lay.d_h))
    if not params.soft_decoding:
        s = np.sign(s)
    w = np.where(lay.band == 0, params.ll_weight, 1.0)
    acc = np.bincount(lay.bit_index, weights=w * s, minlength=P)
    null = np.sqrt(np.bincount(lay.bit_index, weights=w * w, minlength=P) / np.pi)
    return acc, null


def confidence_z(img_rgb, P, secret, params) -> float:
    """~1 for an unmarked or desynchronised image; ~sqrt(pi R) when aligned."""
    acc, null = soft_scores(img_rgb, P, secret, params)
    return float(np.mean(np.abs(acc)) / np.mean(null))


# =====================================================================
# Blind self-synchronisation
# =====================================================================
_R = Image.Resampling


def _inv_rotate(img, a):
    return np.asarray(Image.fromarray(img).rotate(-float(a), resample=_R.BICUBIC), dtype=np.uint8)


def _inv_shift(img, dx, dy):
    out = np.zeros_like(img)
    h, w = img.shape[:2]
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[yd, xd] = img[ys, xs]
    return out


def _inv_scale(img, m):
    """Undo a magnification m about the image centre."""
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h / m))), max(1, int(round(w / m)))
    r = np.asarray(Image.fromarray(img).resize((nw, nh), _R.BICUBIC), dtype=np.uint8)
    if nh <= h:
        out = np.zeros_like(img)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = r
        return out
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def _inv_shear(img, s, centred):
    h = img.shape[0]
    im = Image.fromarray(img)
    coeffs = (1.0, float(s), -float(s) * h / 2 if centred else 0.0, 0.0, 1.0, 0.0)
    return np.asarray(im.transform(im.size, Image.Transform.AFFINE, coeffs, resample=_R.BICUBIC), dtype=np.uint8)


def resynchronise(img, P, secret, params: BlindHessParams):
    """Return (corrected image, info).  Search only when z(identity) < threshold."""
    t0 = time.perf_counter()
    z0 = confidence_z(img, P, secret, params)
    info = dict(z_identity=z0, searched=False, transform="identity", z=z0, trials=1)
    if z0 >= params.resync_z_threshold:
        info["time_s"] = time.perf_counter() - t0
        return img, info
    info["searched"] = True
    best = [z0, "identity", img]
    trials = 1

    def scan(cands):
        nonlocal trials
        local = [-1.0, None, None]
        for label, fn in cands:
            out = fn(img)
            z = confidence_z(out, P, secret, params)
            trials += 1
            if z > local[0]:
                local = [z, label, out]
        if local[0] > best[0]:
            best[:] = local
        return local

    def done():
        return best[0] >= params.resync_z_stop

    # 1) rotation: 1 deg grid then 0.1 deg refinement
    rr = params.rot_range
    loc = scan([(f"rotate({a:+.1f})", (lambda im, a=a: _inv_rotate(im, a)))
                for a in np.arange(-rr, rr + 0.5, 1.0) if a != 0])
    a0 = float(loc[1][7:-1])
    scan([(f"rotate({a:+.2f})", (lambda im, a=a: _inv_rotate(im, a)))
          for a in np.arange(a0 - 0.9, a0 + 0.95, 0.1) if abs(a) > 1e-9])
    # 2) scaling (crop-resize, zoom)
    if not done():
        ms = np.exp(np.linspace(np.log(params.scale_min), np.log(params.scale_max), 73))
        loc = scan([(f"scale({m:.4f})", (lambda im, m=m: _inv_scale(im, m))) for m in ms if abs(m - 1) > 1e-6])
        m0 = float(loc[1][6:-1])
        loc = scan([(f"scale({m:.5f})", (lambda im, m=m: _inv_scale(im, m)))
                    for m in m0 * np.exp(np.linspace(-0.03, 0.03, 15))])
        m1 = float(loc[1][6:-1])
        scan([(f"scale({m:.5f})", (lambda im, m=m: _inv_scale(im, m)))
              for m in m1 * np.exp(np.linspace(-0.005, 0.005, 21))])
    # 3) shear (origin- and centre-anchored conventions)
    if not done():
        ss = [s for s in np.round(np.arange(-params.shear_max, params.shear_max + 1e-9, 0.01), 3) if s]
        scan([(f"shear({s:+.2f},{'centre' if c else 'origin'})", (lambda im, s=s, c=c: _inv_shear(im, s, c)))
              for s in ss for c in (False, True)])
    # 4) translation
    if not done():
        k = params.shift_range
        scan([(f"shift({dx},{dy})", (lambda im, dx=dx, dy=dy: _inv_shift(im, dx, dy)))
              for dx in range(-k, k + 1) for dy in range(-k, k + 1) if dx or dy])
    info.update(z=best[0], transform=best[1], trials=trials, time_s=time.perf_counter() - t0)
    return best[2], info


# =====================================================================
# Benchmark-compatible method class
# =====================================================================
class ProposalBlindHess:
    """Blind adaptive dual-domain DWT-Hessenberg watermarking.

    ``embed(host_rgb, watermark_binary) -> (watermarked_rgb, key)``
    ``extract(image_rgb, key, host_rgb=None) -> uint8 {0,255} watermark``
    ``host_rgb`` is accepted for API compatibility and ignored (blind).
    """

    name = "Proposal_Blind_Adaptive_DWT_Hess"

    def __init__(self, params: BlindHessParams | dict | None = None, secret: str = "KB123"):
        self.params = params if isinstance(params, BlindHessParams) else BlindHessParams.from_dict(params)
        self.secret = str(secret)
        self.last_extract_info: dict[str, Any] = {}

    def _payload(self, wm01):
        P = wm01.size
        pn = keyed_rng(self.secret, "pn").integers(0, 2, P).astype(np.uint8)
        return (arnold(wm01, self.params.arnold_iter).ravel() ^ pn), pn

    def embed(self, host_rgb: np.ndarray, watermark_binary: np.ndarray):
        host = np.asarray(host_rgb, dtype=np.uint8)
        if host.ndim != 3 or host.shape[2] != 3:
            raise ValueError(f"Host must be RGB HxWx3 uint8, got {host.shape}")
        wm01 = to_bits01(watermark_binary)
        payload, _ = self._payload(wm01)
        t0 = time.perf_counter()
        marked, stats = embed_core(host, payload, self.secret, self.params)
        stats["embed_time_s"] = time.perf_counter() - t0
        key = BlindHessKey(secret=self.secret, watermark_shape=tuple(wm01.shape), params=self.params, stats=stats)
        return marked, key

    def extract(self, possibly_attacked_rgb: np.ndarray, key: BlindHessKey, host_rgb: np.ndarray | None = None):
        img = np.asarray(possibly_attacked_rgb, dtype=np.uint8)
        shape = tuple(key.watermark_shape)
        P = int(np.prod(shape))
        info: dict[str, Any] = {}
        if key.params.resync:
            img, info = resynchronise(img, P, key.secret, key.params)
        acc, _ = soft_scores(img, P, key.secret, key.params)
        pn = keyed_rng(key.secret, "pn").integers(0, 2, P).astype(np.uint8)
        bits = ((acc < 0).astype(np.uint8) ^ pn).reshape(shape)
        wm01 = arnold(bits, key.params.arnold_iter, inverse=True)
        self.last_extract_info = info
        return (wm01 * 255).astype(np.uint8)

    def detection_z(self, image_rgb: np.ndarray, key: BlindHessKey) -> float:
        """Blind presence statistic (no resync): ~1 unmarked, >>1 marked."""
        return confidence_z(np.asarray(image_rgb, dtype=np.uint8), int(np.prod(key.watermark_shape)), key.secret, key.params)


__all__ = [
    "BlindHessParams", "BlindHessKey", "ProposalBlindHess", "PSNR_PRESETS",
    "hessenberg_features", "embed_core", "soft_scores", "confidence_z", "resynchronise",
]
