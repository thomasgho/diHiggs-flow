import numpy as np
import pytest
import torch

from dihiggs_flow.config import FlowConfig, SelectionConfig, TrainingConfig
from dihiggs_flow.data.events import in_training_region, passes_kinematic_cuts, select
from dihiggs_flow.models.kinematic_model import KinematicModel
from dihiggs_flow.training import ensemble as ensemble_module
from dihiggs_flow.training.ensemble import train_ensemble
from dihiggs_flow.training.trainer import FlowTrainer, NonFiniteLossError

FLOW = FlowConfig(hidden_dims=[16], count_bins=4)
TRAINING = TrainingConfig(epochs=2, bootstraps=2, batch_size=512, log_every=0)


@pytest.fixture(scope="module")
def events(toy_events):
    return in_training_region(select(toy_events, SelectionConfig(ntag=2)), "CRVR")


def test_trainer_reduces_the_loss(events):
    torch.manual_seed(0)
    model = KinematicModel.create(FLOW, events)
    x, c = model.tensors(events)
    history = FlowTrainer(TrainingConfig(epochs=3, log_every=0, batch_size=512)).fit(
        model.flow, x, c
    )
    assert history[-1].val_loss < history[0].val_loss


def test_trainer_stops_on_non_finite_loss(events, monkeypatch):
    model = KinematicModel.create(FLOW, events)
    x, c = model.tensors(events)

    def diverged(x, context):
        return torch.full((len(x),), float("nan"), requires_grad=True)

    monkeypatch.setattr(model.flow, "log_prob", diverged)
    with pytest.raises(NonFiniteLossError):
        FlowTrainer(TrainingConfig(epochs=1, val_fraction=0.0)).fit(model.flow, x, c)


def test_ensemble_members_differ(events):
    members = list(train_ensemble(events, FLOW, TRAINING, torch.device("cpu")))
    assert [m.index for m in members] == [1, 2]
    first, second = (m.model.flow.state_dict() for m in members)
    assert any(not torch.equal(first[k], second[k]) for k in first)


def test_ensemble_retries_then_gives_up(events, monkeypatch):
    calls = []

    def failing_fit(self, flow, x, c):
        calls.append(1)
        raise NonFiniteLossError("simulated")

    monkeypatch.setattr(ensemble_module.FlowTrainer, "fit", failing_fit)
    cfg = TrainingConfig(epochs=1, bootstraps=1, max_retries=2, log_every=0)
    with pytest.raises(RuntimeError, match="3 attempts"):
        list(train_ensemble(events, FLOW, cfg, torch.device("cpu")))
    assert len(calls) == 3


def test_sampling_respects_the_selection(events):
    model = KinematicModel.create(FLOW, events)  # untrained: wide samples
    selection = SelectionConfig(ntag=2, max_deta_hh=1.0)
    sampled = model.sample(
        events[["m_h1", "m_h2"]], accept=lambda f: passes_kinematic_cuts(f, selection)
    )
    deta = np.abs(sampled["eta_h1"] - sampled["eta_h2"])
    assert (deta < 1.0).all()
    assert len(sampled) > 0.99 * len(events)


def test_save_and_load(tmp_path, events):
    model = KinematicModel.create(FLOW, events)
    path = str(tmp_path / "model.pt")
    model.save(path, extra={"seed": 7})
    loaded, extra = KinematicModel.load(path)
    x, c = model.tensors(events.head(10))
    torch.testing.assert_close(loaded.flow.log_prob(x, c), model.flow.log_prob(x, c))
    assert extra == {"seed": 7}
