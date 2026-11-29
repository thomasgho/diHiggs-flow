import numpy as np

from dihiggs_flow.physics.regions import SR_CUT, Region, classify, control_region_box, x_hh


def _plane(n: int = 200):
    m_h1, m_h2 = np.meshgrid(np.linspace(60, 200, n), np.linspace(50, 190, n))
    return m_h1.ravel(), m_h2.ravel()


def test_signal_region_is_defined_by_x_hh():
    m_h1, m_h2 = _plane()
    regions = classify(m_h1, m_h2)
    in_sr = regions == Region.SR
    assert np.all(x_hh(m_h1[in_sr], m_h2[in_sr]) < SR_CUT)
    assert np.all(x_hh(m_h1[~in_sr], m_h2[~in_sr]) >= SR_CUT)


def test_sr_centre_and_far_away_points():
    assert classify(np.array([120.0]), np.array([110.0]))[0] == Region.SR
    assert classify(np.array([300.0]), np.array([300.0]))[0] == Region.OUTSIDE


def test_box_contains_every_analysis_region():
    m_h1, m_h2 = _plane()
    inside_regions = classify(m_h1, m_h2) != Region.OUTSIDE
    assert np.all(control_region_box().contains(m_h1[inside_regions], m_h2[inside_regions]))
