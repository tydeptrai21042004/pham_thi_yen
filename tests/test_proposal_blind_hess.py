"""Contracts of the revised blind proposal (proposal_blind_hess)."""
from pathlib import Path

import numpy as np
import sys
import pytest
from scipy.linalg import hessenberg

from watermarklab.common.attack import AttackConfig, apply_attack
from watermarklab.common.io_utils import load_host_rgb, load_watermark_binary
from watermarklab.common.metrics import ber, psnr
from watermarklab.methods import build_methods
from watermarklab.methods.proposal_blind_hess import (
    BlindHessParams, ProposalBlindHess, hessenberg_features, confidence_z,
)

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "data" / "host" / "tiffany.bmp"
WM = ROOT / "data" / "watermark" / "wm.png"
sys.path.insert(0, str(ROOT / "scripts"))
from run_blind_revision_experiments import load_wm


@pytest.fixture(scope="module")
def setup():
    host = load_host_rgb(HOST)
    wm = load_wm("W1", 32)
    m = ProposalBlindHess()
    marked, key = m.embed(host, wm)
    return host, wm, m, marked, key


def test_closed_form_matches_scipy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(300, 4, 4)) * 40
    r, phi, h22, _, beta = hessenberg_features(A)
    for i in range(len(A)):
        H, Q = hessenberg(A[i], calc_q=True)
        assert np.allclose(Q[:, 0], [1, 0, 0, 0])
        assert abs(abs(H[1, 0]) - r[i]) < 1e-8
        assert abs(Q[1, 1] ** 2 + Q[2, 1] ** 2 - phi[i]) < 1e-8
        assert abs(H[1, 1] - h22[i]) < 1e-7
        assert abs(np.cos(beta[i]) ** 2 - phi[i]) < 1e-8


def test_updates_preserve_mode_feature():
    """Lemma 3: the H update keeps v (so |h21|); the Q update keeps ||v||."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(200, 4, 4)) * 30
    r, _, h22, v, beta = hessenberg_features(A)
    q2 = np.zeros((200, 4)); q2[:, 1:] = v / r[:, None]
    d = rng.normal(size=200) * 5
    A_h = A + d[:, None, None] * q2[:, :, None] * q2[:, None, :]
    r_h, _, h22_h, _, _ = hessenberg_features(A_h)
    assert np.allclose(r_h, r) and np.allclose(h22_h, h22 + d)
    nb = np.clip(beta + 0.2, -1.5, 1.5)
    rho = np.hypot(v[:, 0], v[:, 1]); sc = r * np.cos(nb) / rho
    A_q = A.copy(); A_q[:, 1:, 0] = np.stack([v[:, 0] * sc, v[:, 1] * sc, r * np.sin(nb)], 1)
    r_q, _, _, _, beta_q = hessenberg_features(A_q)
    assert np.allclose(r_q, r) and np.allclose(beta_q, nb)


def test_clean_extraction_exact_and_psnr(setup):
    host, wm, m, marked, key = setup
    assert marked.dtype == np.uint8 and marked.shape == host.shape
    assert 39.0 < psnr(host, marked) < 42.0
    out = m.extract(marked, key)
    assert out.shape == wm.shape and set(np.unique(out)) <= {0, 255}
    assert ber(wm, out) == 0.0


def test_key_has_no_side_information(setup):
    *_, key = setup
    fields = set(vars(key))
    assert fields == {"secret", "watermark_shape", "params", "stats"}
    assert all(np.isscalar(v) or isinstance(v, (list, str)) for v in key.stats.values())


def test_no_false_positive_unmarked_and_wrong_key(setup):
    host, wm, m, marked, key = setup
    assert 0.40 < ber(wm, m.extract(host, key)) < 0.60
    wrong = ProposalBlindHess(params=key.params, secret="not-the-key")
    _, kw = wrong.embed(host, wm)
    assert 0.40 < ber(wm, wrong.extract(marked, kw)) < 0.60
    assert m.detection_z(host, key) < 1.2 < m.detection_z(marked, key)


@pytest.mark.parametrize("cfg", [
    AttackConfig("rot10", "rotation", {"degrees": 10.0}),
    AttackConfig("tr55", "translation", {"shift_x": 5, "shift_y": 5}),
    AttackConfig("shear", "shear", {"shear_x": 0.10, "shear_y": 0.0, "fill": 0}),
])
def test_blind_resynchronisation(setup, cfg):
    host, wm, m, marked, key = setup
    assert ber(wm, m.extract(apply_attack(marked, cfg), key)) < 0.05
    assert m.last_extract_info["searched"]


def test_capacity_error():
    host = load_host_rgb(HOST)
    big = np.zeros((128, 128), np.uint8)
    with pytest.raises(ValueError, match="Capacity"):
        ProposalBlindHess().embed(host, big)


def test_registered_in_benchmark():
    methods = build_methods(["proposal_blind"], blind_options={"params": {"preset": "psnr42"}})
    m = methods["proposal_blind"]
    assert isinstance(m, ProposalBlindHess) and m.params.preset == "psnr42"
    assert BlindHessParams.from_dict({"subbands": "LL,LH"}).subbands == ("LL", "LH")
