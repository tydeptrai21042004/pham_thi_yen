"""Bit-exact, low-overhead replacement for ``scipy.linalg.hessenberg`` on the
small real blocks (4x4, 8x8, 16x16) used by the proposal.

``scipy.linalg.hessenberg(a, calc_q)`` for a real float64 matrix does:
    gebal(a, permute=0)  -> identity balancing (scale=0, permute=0): lo=0, hi=n-1
    gehrd(ba, lo, hi, lwork)      (LAPACK dgehrd)
    h = triu(hq, -1)
    orghr(hq, tau, lo, hi, lwork) (LAPACK dorghr)   if calc_q
This module calls the SAME LAPACK routines with the same arguments, so the
results are bit-identical; it only removes the per-call Python overhead
(input validation, LAPACK workspace queries, ``np.triu`` mask construction).
For the proposal this is ~0.3 million calls per 512x512 image.

A small cache also returns the decomposition of a block that was already
decomposed (the same host block is decomposed by the Q candidate, both H
candidates and the contrastive check).  Copies are returned, so callers may
modify the outputs exactly as with SciPy.

Set the environment variable WATERMARKLAB_SCIPY_HESSENBERG=1 to fall back to
``scipy.linalg.hessenberg`` (used by the equivalence test).
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
from scipy.linalg import hessenberg as _scipy_hessenberg
from scipy.linalg.lapack import dgehrd, dgehrd_lwork, dorghr, dorghr_lwork

_USE_SCIPY = os.environ.get("WATERMARKLAB_SCIPY_HESSENBERG", "0") == "1"
_LWORK: dict[int, tuple[int, int]] = {}
_MASK: dict[int, np.ndarray] = {}
_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_CACHE_MAX = 64


def _lwork(n: int) -> tuple[int, int]:
    if n not in _LWORK:
        # identical to scipy.linalg._decomp_lu._compute_lwork rounding for real types
        w1, info1 = dgehrd_lwork(n, lo=0, hi=n - 1)
        w2, info2 = dorghr_lwork(n, lo=0, hi=n - 1)
        if info1 != 0 or info2 != 0:
            raise ValueError("LAPACK workspace query failed")
        _LWORK[n] = (max(int(np.nextafter(np.float32(w1.real), np.inf)), 1),
                     max(int(np.nextafter(np.float32(w2.real), np.inf)), 1))
        _MASK[n] = np.tri(n, n, -2, dtype=bool)          # strictly below the first sub-diagonal
    return _LWORK[n]


def _decompose(a: np.ndarray):
    n = a.shape[0]
    lw_h, lw_q = _lwork(n)
    hq, tau, info = dgehrd(np.array(a, dtype=np.float64, order="F"), lo=0, hi=n - 1, lwork=lw_h, overwrite_a=1)
    if info < 0:
        raise ValueError(f"illegal value in argument {-info} of internal gehrd (hessenberg)")
    h = np.where(_MASK[n], np.zeros(1, hq.dtype), hq)    # == np.triu(hq, -1)
    q, info = dorghr(a=hq, tau=tau, lo=0, hi=n - 1, lwork=lw_q, overwrite_a=1)
    if info < 0:
        raise ValueError(f"illegal value in argument {-info} of internal orghr (hessenberg)")
    return h, q


def hessenberg(a, calc_q: bool = False, overwrite_a: bool = False, check_finite: bool = True):
    if _USE_SCIPY:
        return _scipy_hessenberg(a, calc_q=calc_q, overwrite_a=overwrite_a, check_finite=check_finite)
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] <= 2 or a.dtype != np.float64:
        return _scipy_hessenberg(a, calc_q=calc_q, overwrite_a=overwrite_a, check_finite=check_finite)
    if check_finite and not np.isfinite(a).all():
        raise ValueError("array must not contain infs or NaNs")
    key = (a.shape[0], a.tobytes())
    hit = _CACHE.get(key)
    if hit is None:
        h, q = _decompose(a)
        _CACHE[key] = (h, q)
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    else:
        h, q = hit
        _CACHE.move_to_end(key)
    if calc_q:
        return h.copy(), q.copy()
    return h.copy()
