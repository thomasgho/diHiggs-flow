import numpy as np
import pandas as pd
import pytest

from dihiggs_flow.physics.kinematics import (
    FEATURES,
    decode,
    dihiggs_observables,
    encode,
    is_physical,
    reconstruct,
)


@pytest.fixture
def candidates() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame(
        {
            "pT_h1": rng.uniform(30, 400, n),
            "pT_h2": rng.uniform(30, 400, n),
            "eta_h1": rng.uniform(-2.5, 2.5, n),
            "eta_h2": rng.uniform(-2.5, 2.5, n),
            "dphi_hh": rng.uniform(0.01, np.pi - 0.01, n),
            "m_h1": rng.uniform(80, 170, n),
            "m_h2": rng.uniform(70, 160, n),
        }
    )


def test_observables_match_vector(candidates):
    vector = pytest.importorskip("vector")
    c = candidates
    h1 = vector.array(
        {"pt": c["pT_h1"], "eta": c["eta_h1"], "phi": 0 * c["pT_h1"], "mass": c["m_h1"]}
    )
    h2 = vector.array(
        {"pt": c["pT_h2"], "eta": c["eta_h2"], "phi": c["dphi_hh"], "mass": c["m_h2"]}
    )
    hh = h1 + h2
    h1_rest = h1.boostCM_of_p4(hh)

    ours = dihiggs_observables(candidates)
    np.testing.assert_allclose(ours["m_hh"], hh.mass, rtol=1e-6)
    np.testing.assert_allclose(ours["pT_hh"], hh.pt, rtol=1e-6)
    np.testing.assert_allclose(ours["absCosThetaStar"], np.abs(np.cos(h1_rest.theta)), atol=1e-6)


def test_observables_are_symmetric_under_candidate_swap(candidates):
    swapped = candidates.rename(
        columns={
            "pT_h1": "pT_h2",
            "pT_h2": "pT_h1",
            "eta_h1": "eta_h2",
            "eta_h2": "eta_h1",
            "m_h1": "m_h2",
            "m_h2": "m_h1",
        }
    )
    a, b = dihiggs_observables(candidates), dihiggs_observables(swapped)
    np.testing.assert_allclose(a["m_hh"], b["m_hh"], rtol=1e-9)
    np.testing.assert_allclose(a["absCosThetaStar"], b["absCosThetaStar"], atol=1e-9)


def test_encode_decode_round_trip(candidates):
    features = encode(*(candidates[c] for c in ("pT_h1", "pT_h2", "eta_h1", "eta_h2", "dphi_hh")))
    assert list(features.columns) == FEATURES
    assert is_physical(features).all()
    decoded = decode(features)
    for column in decoded.columns:
        np.testing.assert_allclose(decoded[column], candidates[column])


def test_reconstruct_has_all_columns(candidates):
    features = encode(*(candidates[c] for c in ("pT_h1", "pT_h2", "eta_h1", "eta_h2", "dphi_hh")))
    table = reconstruct(features, candidates[["m_h1", "m_h2"]])
    expected = set(FEATURES) | {
        "pT_h1",
        "pT_h2",
        "dphi_hh",
        "m_h1",
        "m_h2",
        "m_hh",
        "m_hh_cor2",
        "absCosThetaStar",
        "pT_hh",
    }
    assert set(table.columns) == expected
    assert len(table.columns) == len(expected)


def test_unphysical_dphi_is_flagged():
    features = pd.DataFrame({"log_dphi_hh": [0.0, np.log(np.pi) + 0.1]})
    assert list(is_physical(features)) == [True, False]
