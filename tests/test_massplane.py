import numpy as np
import pytest

from dihiggs_flow.config import MassPlaneConfig, SelectionConfig
from dihiggs_flow.data.events import in_mass_plane_box, select
from dihiggs_flow.models.massplane import MassPlaneGP
from dihiggs_flow.physics.regions import in_signal_region


@pytest.fixture(scope="module")
def box_events(toy_events):
    return in_mass_plane_box(select(toy_events, SelectionConfig(ntag=2)))


@pytest.fixture(scope="module")
def gp(box_events):
    return MassPlaneGP(MassPlaneConfig(bins=(25, 25))).fit(box_events["m_h1"], box_events["m_h2"])


def test_signal_region_is_blinded(box_events, gp):
    # Moving the SR events elsewhere inside the SR must not change the fit input.
    moved = box_events.copy()
    sr = in_signal_region(moved["m_h1"], moved["m_h2"])
    moved.loc[sr, ["m_h1", "m_h2"]] = [120.0, 110.0]
    refit = MassPlaneGP(MassPlaneConfig(bins=(25, 25))).fit(moved["m_h1"], moved["m_h2"])
    np.testing.assert_array_equal(gp.counts, refit.counts)
    assert gp.n_outside_sr == int((~sr).sum())


def test_signal_region_yield_close_to_truth(box_events, gp):
    truth = in_signal_region(box_events["m_h1"], box_events["m_h2"]).sum()
    assert gp.signal_region_yield() == pytest.approx(truth, rel=0.1)


def test_samples_are_in_the_box_and_reproducible(gp):
    first, second = gp.sample(2000, seed=3), gp.sample(2000, seed=3)
    assert first.equals(second)
    assert gp.box.contains(first["m_h1"], first["m_h2"]).all()


def test_unfitted_gp_raises():
    with pytest.raises(RuntimeError):
        MassPlaneGP(MassPlaneConfig()).sample(10)
