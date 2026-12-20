"""Compact, authenticated-encrypted storage of the proposal's side information S.

The proposal is semi-blind: extraction needs S = (mode flags F, H-position
indices, payload metadata, parameters).  S is derived during embedding and
depends on the watermark, so it must be protected like the secret key.

pack_side_info / unpack_side_info
    Lossless, versioned binary format containing only what extraction needs:
      * flags F in {0,1,2}: 2 bits per scheduled block
      * H-position index of every H-domain block: ceil(log2 |codebook|) bits
        (for 4x4 blocks the codebook is {h22, h21} -> 1 bit)
      * payload metadata + parameters: JSON (floats round-trip exactly), zlib
    Diagnostics (per-block BSS/MSE lists, schedule copy, error log) are dropped.

seal_side_info / open_side_info
    AES-256-GCM (confidentiality + integrity).  The 256-bit key is derived from
    the owner's secret K with scrypt (salted).  A wrong secret or any modified
    byte raises SideInfoAuthError, so a forged or tampered S is rejected
    instead of silently producing a watermark.

Embedding and extraction results are unchanged: open_side_info returns a
ProposalKey whose extraction output is bit-identical to the original key.
"""
from __future__ import annotations

import json
import math
import os
import struct
import zlib
from dataclasses import fields

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.exceptions import InvalidTag

from watermarklab.methods.proposal_qh_dwt_hess import ProposalKey, ProposalParams

MAGIC_PLAIN = b"WMSI"
MAGIC_SEALED = b"WMSE"
VERSION = 1
_DIAGNOSTIC_FIELDS = ("support_counts", "embedding_errors", "selected_bss", "selected_mse", "schedule")


class SideInfoAuthError(Exception):
    """Wrong secret key or modified side-information file."""


# ------------------------------------------------------------------ bit packing
def _pack_bits(values: np.ndarray, width: int) -> bytes:
    if values.size == 0 or width == 0:
        return b""
    bits = ((values[:, None] >> np.arange(width - 1, -1, -1)) & 1).astype(np.uint8).ravel()
    return np.packbits(bits).tobytes()


def _unpack_bits(data: bytes, count: int, width: int) -> np.ndarray:
    if count == 0 or width == 0:
        return np.zeros(count, dtype=np.int64)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: count * width].reshape(count, width)
    return (bits.astype(np.int64) * (1 << np.arange(width - 1, -1, -1))).sum(axis=1)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# ------------------------------------------------------------------ plain codec
def pack_side_info(key: ProposalKey) -> bytes:
    flags = np.asarray(key.flags, dtype=np.int64)
    if flags.size and (flags.min() < 0 or flags.max() > 3):
        raise ValueError("flags must be in 0..3")
    hpos = np.asarray(key.hpos_list, dtype=np.int64)
    is_h = flags == 1
    codebook = sorted(set(int(v) for v in hpos[is_h]))
    width_h = max(1, math.ceil(math.log2(len(codebook)))) if len(codebook) > 1 else 0
    lookup = {v: i for i, v in enumerate(codebook)}
    h_codes = np.array([lookup[int(v)] for v in hpos[is_h]], dtype=np.int64)
    non_h = hpos[~is_h]
    hpos_none = int(non_h[0]) if non_h.size else -1
    if non_h.size and not np.all(non_h == hpos_none):
        raise ValueError("non-H blocks must share one 'none' H-position code")
    header = {
        "n_blocks": int(flags.size),
        "h_codebook": codebook,
        "h_width": int(width_h),
        "hpos_none": hpos_none,
        "repeat_factor": int(key.repeat_factor),
        "usable_blocks": int(key.usable_blocks),
        "total_blocks": int(key.total_blocks),
        "params": _json_safe(key.params.to_dict()),
        "payload_meta": _json_safe(key.payload_meta),
    }
    hdr = zlib.compress(json.dumps(header, separators=(",", ":"), allow_nan=True).encode("utf-8"), 9)
    fbits = _pack_bits(flags, 2)
    hbits = _pack_bits(h_codes, width_h)
    body = struct.pack(">III", len(hdr), len(fbits), len(hbits)) + hdr + fbits + hbits
    return MAGIC_PLAIN + bytes([VERSION]) + body


def unpack_side_info(blob: bytes) -> ProposalKey:
    if blob[:4] != MAGIC_PLAIN or blob[4] != VERSION:
        raise ValueError("not a version-1 side-information blob")
    lh, lf, lb = struct.unpack(">III", blob[5:17])
    p = 17
    header = json.loads(zlib.decompress(blob[p:p + lh]).decode("utf-8")); p += lh
    n = int(header["n_blocks"])
    flags = _unpack_bits(blob[p:p + lf], n, 2); p += lf
    is_h = flags == 1
    codes = _unpack_bits(blob[p:p + lb], int(is_h.sum()), int(header["h_width"]))
    codebook = header["h_codebook"]
    hpos = np.full(n, int(header["hpos_none"]), dtype=np.int64)
    if codebook:
        hpos[is_h] = np.asarray(codebook, dtype=np.int64)[codes] if len(codebook) > 1 else codebook[0]
    kwargs = dict(
        flags=[int(v) for v in flags],
        hpos_list=[int(v) for v in hpos],
        payload_meta=header["payload_meta"],
        params=ProposalParams.from_dict(header["params"]),
        repeat_factor=int(header["repeat_factor"]),
        usable_blocks=int(header["usable_blocks"]),
        total_blocks=int(header["total_blocks"]),
    )
    names = {f.name for f in fields(ProposalKey)}
    return ProposalKey(**{k: v for k, v in kwargs.items() if k in names})


# ------------------------------------------------------------------ authenticated encryption
def _derive_key(secret: str | bytes, salt: bytes, n: int) -> bytes:
    secret_b = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    return Scrypt(salt=salt, length=32, n=n, r=8, p=1).derive(secret_b)


def seal_side_info(key: ProposalKey, secret: str | bytes, scrypt_n: int = 2 ** 15) -> bytes:
    plain = pack_side_info(key)
    salt, nonce = os.urandom(16), os.urandom(12)
    k = _derive_key(secret, salt, scrypt_n)
    aad = MAGIC_SEALED + bytes([VERSION]) + struct.pack(">I", scrypt_n)
    ct = AESGCM(k).encrypt(nonce, plain, aad)
    return aad + salt + nonce + ct


def open_side_info(blob: bytes, secret: str | bytes) -> ProposalKey:
    if blob[:4] != MAGIC_SEALED or blob[4] != VERSION:
        raise SideInfoAuthError("not a sealed version-1 side-information file")
    aad = blob[:9]
    scrypt_n = struct.unpack(">I", blob[5:9])[0]
    salt, nonce, ct = blob[9:25], blob[25:37], blob[37:]
    try:
        plain = AESGCM(_derive_key(secret, salt, scrypt_n)).decrypt(nonce, ct, aad)
    except InvalidTag as exc:
        raise SideInfoAuthError("wrong secret key or tampered side information") from exc
    return unpack_side_info(plain)
