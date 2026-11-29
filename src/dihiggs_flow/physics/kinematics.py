import numpy as np
import numpy.typing as npt
import pandas as pd

FEATURES: list[str] = ["log_pT_h1", "log_pT_h2", "eta_h1", "eta_h2", "log_dphi_hh"]
CONTEXT: list[str] = ["m_h1", "m_h2"]

# Nominal Higgs mass used for the m_hh mass correction, in GeV.
HIGGS_MASS = 125.0

type Array = npt.NDArray[np.float64]


def encode(
    pT_h1: npt.ArrayLike,
    pT_h2: npt.ArrayLike,
    eta_h1: npt.ArrayLike,
    eta_h2: npt.ArrayLike,
    dphi_hh: npt.ArrayLike,
) -> pd.DataFrame:
    """Physical candidate kinematics -> flow features."""
    return pd.DataFrame(
        {
            "log_pT_h1": np.log(pT_h1),
            "log_pT_h2": np.log(pT_h2),
            "eta_h1": np.asarray(eta_h1, dtype=float),
            "eta_h2": np.asarray(eta_h2, dtype=float),
            "log_dphi_hh": np.log(np.pi - np.abs(dphi_hh)),
        }
    )


def decode(features: pd.DataFrame) -> pd.DataFrame:
    """Flow features -> physical candidate kinematics."""
    return pd.DataFrame(
        {
            "pT_h1": np.exp(features["log_pT_h1"].to_numpy()),
            "pT_h2": np.exp(features["log_pT_h2"].to_numpy()),
            "eta_h1": features["eta_h1"].to_numpy(),
            "eta_h2": features["eta_h2"].to_numpy(),
            "dphi_hh": np.pi - np.exp(features["log_dphi_hh"].to_numpy()),
        }
    )


def is_physical(features: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """True where the encoded azimuthal separation lies in [0, pi]."""
    return features["log_dphi_hh"].to_numpy() <= np.log(np.pi)


def _four_momentum(pT: Array, eta: Array, phi: Array, m: Array) -> Array:
    """(E, px, py, pz) with shape (4, N)."""
    px, py, pz = pT * np.cos(phi), pT * np.sin(phi), pT * np.sinh(eta)
    energy = np.sqrt(px**2 + py**2 + pz**2 + m**2)
    return np.stack([energy, px, py, pz])


def _invariant_mass(p: Array) -> Array:
    return np.sqrt(np.maximum(p[0] ** 2 - np.sum(p[1:] ** 2, axis=0), 0.0))


def _boost(p: Array, beta: Array) -> Array:
    """Lorentz-boost four-momenta ``p`` (4, N) by velocities ``beta`` (3, N)."""
    beta2 = np.sum(beta**2, axis=0)
    gamma = 1.0 / np.sqrt(1.0 - beta2)
    beta_dot_p = np.sum(beta * p[1:], axis=0)
    # (gamma - 1) / beta^2 -> gamma^2 / (gamma + 1), which is finite at beta = 0
    factor = gamma**2 / (gamma + 1.0) * beta_dot_p + gamma * p[0]
    energy = gamma * (p[0] + beta_dot_p)
    return np.concatenate([energy[None], p[1:] + factor * beta])


def dihiggs_observables(candidates: pd.DataFrame) -> pd.DataFrame:
    """m_hh, mass-corrected m_hh, |cos theta*| and pT_hh.

    ``candidates`` needs the columns pT_h1, pT_h2, eta_h1, eta_h2, dphi_hh,
    m_h1 and m_h2. Candidate 1 is placed at phi = 0 and candidate 2 at
    phi = dphi_hh. theta* is the polar angle of candidate 1 in the di-Higgs
    rest frame.
    """
    col = {
        name: candidates[name].to_numpy(dtype=float)
        for name in ("pT_h1", "pT_h2", "eta_h1", "eta_h2", "dphi_hh", "m_h1", "m_h2")
    }
    h1 = _four_momentum(col["pT_h1"], col["eta_h1"], np.zeros_like(col["pT_h1"]), col["m_h1"])
    h2 = _four_momentum(col["pT_h2"], col["eta_h2"], col["dphi_hh"], col["m_h2"])
    hh = h1 + h2

    h1_rest = _boost(h1, -hh[1:] / hh[0])
    p_rest = np.sqrt(np.sum(h1_rest[1:] ** 2, axis=0))
    cos_theta_star = np.divide(h1_rest[3], p_rest, out=np.zeros_like(p_rest), where=p_rest > 0)

    m_hh = _invariant_mass(hh)
    return pd.DataFrame(
        {
            "m_hh": m_hh,
            "m_hh_cor2": m_hh - col["m_h1"] - col["m_h2"] + 2 * HIGGS_MASS,
            "absCosThetaStar": np.abs(cos_theta_star),
            "pT_hh": np.hypot(hh[1], hh[2]),
        }
    )


def reconstruct(features: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Features and masses -> one table with features, kinematics and observables."""
    features = features.reset_index(drop=True)
    candidates = pd.concat([decode(features), context[CONTEXT].reset_index(drop=True)], axis=1)
    return pd.concat(
        [
            features,
            candidates.drop(columns=["eta_h1", "eta_h2"]),
            dihiggs_observables(candidates),
        ],
        axis=1,
    )
