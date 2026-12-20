"""Bit-exactness of the fast Hessenberg path and the side-information codec."""
from pathlib import Path
import numpy as np
import pytest
from scipy.linalg import hessenberg as scipy_hessenberg

from watermarklab.methods.fast_hessenberg import hessenberg as fast_hessenberg

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("n", [4, 8, 16])
def test_fast_hessenberg_bit_identical(n):
    rng = np.random.default_rng(n)
    for t in range(2000 if n == 4 else 300):
        a = rng.normal(size=(n, n)) * rng.choice([0.01, 1.0, 50.0, 300.0])
        if t % 3 == 0:
            a = np.rint(a)
        h1, q1 = scipy_hessenberg(a, calc_q=True)
        h2, q2 = fast_hessenberg(a, calc_q=True)
        assert np.array_equal(h1, h2) and np.array_equal(q1, q2)
        assert np.array_equal(scipy_hessenberg(a), fast_hessenberg(a))


def test_fast_hessenberg_returns_copies_and_rejects_nonfinite():
    a = np.arange(16, dtype=np.float64).reshape(4, 4)
    h, q = fast_hessenberg(a, calc_q=True)
    h[:] = 0
    h2, _ = fast_hessenberg(a, calc_q=True)
    assert not np.all(h2 == 0)
    with pytest.raises(ValueError):
        fast_hessenberg(np.full((4, 4), np.nan))


def test_side_info_roundtrip_and_authentication():
    from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary
    from watermarklab.methods.proposal_qh_dwt_hess import ProposalQHDWTHess
    from watermarklab.methods.side_info_codec import (open_side_info, pack_side_info, seal_side_info,
                                                      unpack_side_info, SideInfoAuthError)
    host = load_host_rgb(ROOT / "data" / "host" / "tiffany.bmp")
    wm = load_watermark_binary(ROOT / "data" / "watermark" / "wm.png", size=64)
    m = ProposalQHDWTHess()
    marked, key = m.embed(host, wm)
    k_plain = unpack_side_info(pack_side_info(key))
    sealed = seal_side_info(key, "secret", scrypt_n=2 ** 12)
    k_sealed = open_side_info(sealed, "secret")
    ref = m.extract(marked, key, host_rgb=None)
    for k in (k_plain, k_sealed):
        assert k.flags == key.flags and k.hpos_list == key.hpos_list
        assert np.array_equal(m.extract(marked, k, host_rgb=None), ref)
    assert len(sealed) < 20_000
    with pytest.raises(SideInfoAuthError):
        open_side_info(sealed, "wrong")
    bad = bytearray(sealed); bad[-5] ^= 1
    with pytest.raises(SideInfoAuthError):
        open_side_info(bytes(bad), "secret")
