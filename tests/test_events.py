import numpy as np
import pytest

from dihiggs_flow.config import SelectionConfig
from dihiggs_flow.data.events import COLUMNS, in_training_region, read_events, select
from dihiggs_flow.data.scaling import Standardizer
from dihiggs_flow.physics.regions import Region


def test_toy_events_have_the_input_format(toy_events):
    assert set(COLUMNS) <= set(toy_events.columns)
    assert set(toy_events["kinematic_region"]) == {int(r) for r in Region}


def test_read_events_checks_columns(tmp_path, toy_events):
    path = str(tmp_path / "events.parquet")
    toy_events.drop(columns=["ntag"]).to_parquet(path)
    with pytest.raises(ValueError, match="ntag"):
        read_events(path)


def test_read_events_rejects_unknown_formats(tmp_path):
    with pytest.raises(ValueError, match="parquet"):
        read_events(str(tmp_path / "events.csv"))


@pytest.mark.parametrize("ntag", [2, 4])
def test_selection(toy_events, ntag):
    selected = select(toy_events, SelectionConfig(ntag=ntag, max_deta_hh=1.5))
    assert (selected["ntag"] == 2).all() if ntag == 2 else (selected["ntag"] >= 4).all()
    assert not selected["pass_vbf_sel"].any()
    assert ((selected["eta_h1"] - selected["eta_h2"]).abs() < 1.5).all()


def test_training_region(toy_events):
    events = in_training_region(toy_events, "CRVR")
    assert set(events["kinematic_region"]) == {Region.CR, Region.VR}


def test_standardizer_round_trip():
    x = np.random.default_rng(0).normal(3.0, 2.0, size=(500, 3))
    scaler = Standardizer.from_data(x)
    z = scaler.transform(x)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-12)
    restored = Standardizer.from_state_dict(scaler.state_dict())
    np.testing.assert_allclose(restored.inverse_transform(z), x)
