"""Toy events with the columns of the real input, used as test data.

They are not a physics model. The candidate momenta grow with the candidate
masses, so the flow has a genuine conditional dependence to learn.
"""

import numpy as np
import pandas as pd

from dihiggs_flow.physics.kinematics import encode
from dihiggs_flow.physics.regions import classify, control_region_box

# Margin around the control-region box in which masses are generated, in GeV.
_MARGIN = 15.0


def _sample_masses(n: int, rng: np.random.Generator) -> np.ndarray:
    """Smoothly falling, correlated (m_h1, m_h2) background, by accept-reject."""
    box = control_region_box()
    lo = np.array([box.m_h1[0], box.m_h2[0]]) - _MARGIN
    hi = np.array([box.m_h1[1], box.m_h2[1]]) + _MARGIN

    def density(m: np.ndarray) -> np.ndarray:
        falling = np.exp(-(m[:, 0] - lo[0]) / 60.0 - (m[:, 1] - lo[1]) / 70.0)
        return falling * (1.0 + 0.3 * np.cos((m[:, 0] - m[:, 1]) / 40.0))

    ceiling = 1.3  # bound on density() over the box
    accepted = []
    n_accepted = 0
    while n_accepted < n:
        proposal = rng.uniform(lo, hi, size=(2 * n, 2))
        keep = rng.uniform(0.0, ceiling, size=2 * n) < density(proposal)
        accepted.append(proposal[keep])
        n_accepted += int(keep.sum())
    return np.concatenate(accepted)[:n]


def generate(n_events: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    masses = _sample_masses(n_events, rng)
    m_h1, m_h2 = masses[:, 0], masses[:, 1]

    pT_h1 = np.exp(rng.normal(np.log(m_h1) + 0.15, 0.35))
    pT_h2 = np.exp(rng.normal(np.log(m_h2) - 0.10, 0.35))
    eta_h1 = rng.normal(0.0, 1.1, n_events)
    eta_h2 = eta_h1 + rng.normal(0.0, 0.8, n_events)
    dphi_hh = np.pi - np.mod(rng.gamma(2.0, 0.25, n_events), np.pi)

    events = encode(pT_h1, pT_h2, eta_h1, eta_h2, dphi_hh)
    events["m_h1"] = m_h1
    events["m_h2"] = m_h2
    events["ntag"] = np.where(rng.uniform(size=n_events) < 0.3, 4, 2)
    events["kinematic_region"] = classify(m_h1, m_h2)
    events["pass_vbf_sel"] = rng.uniform(size=n_events) < 0.05
    return events
