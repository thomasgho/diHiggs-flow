"""
1. :func:`fit_massplane` - fit the GP and sample candidate masses.
2. :func:`train_flows`   - train the ensemble and sample kinematics.
3. :func:`evaluate`      - closure chi2/ndf and plots.
"""

import json
import logging
import re
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from .config import Config, save_config
from .data.events import (
    in_mass_plane_box,
    in_training_region,
    passes_kinematic_cuts,
    read_events,
    select,
)
from .evaluation.metrics import closure_chi2
from .evaluation.plots import plot_closure
from .models.massplane import MassPlaneGP
from .physics.kinematics import CONTEXT, FEATURES, is_physical, reconstruct
from .physics.regions import in_signal_region
from .runtime import resolve_device
from .training.ensemble import train_ensemble

log = logging.getLogger(__name__)


class RunDirectory:
    """File layout of a run."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def create(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    @property
    def massplane_samples(self) -> Path:
        return self.root / "massplane_samples.parquet"

    @property
    def massplane_summary(self) -> Path:
        return self.root / "massplane.json"

    @property
    def training_history(self) -> Path:
        return self.root / "training_history.json"

    @property
    def closure_plot(self) -> Path:
        return self.root / "closure.png"

    def model(self, index: int) -> Path:
        return self.root / f"model_{index}.pt"

    def closure(self, index: int) -> Path:
        return self.root / f"closure_{index}.parquet"

    def signal_region(self, index: int) -> Path:
        return self.root / f"sr_{index}.parquet"

    def read_members(self, kind: str) -> list[pd.DataFrame]:
        """All ``closure`` or ``sr`` tables, ordered by member index."""
        pattern = re.compile(rf"{kind}_(\d+)\.parquet")
        found = sorted(
            (int(match.group(1)), path)
            for path in self.root.glob(f"{kind}_*.parquet")
            if (match := pattern.fullmatch(path.name))
        )
        if not found:
            raise FileNotFoundError(f"no {kind}_<i>.parquet files in {self.root}")
        return [pd.read_parquet(path) for _, path in found]


def _training_events(config: Config) -> pd.DataFrame:
    events = select(read_events(config.data), config.selection)
    events = in_training_region(events, config.training.region)
    if events.empty:
        raise ValueError(f"no events pass the selection in region {config.training.region}")
    return events


def fit_massplane(config: Config) -> MassPlaneGP:
    """Stage 1: fit the GP to the blinded mass plane and sample from it."""
    run = RunDirectory(config.output_dir)
    run.create()
    events = in_mass_plane_box(select(read_events(config.data), config.selection))
    gp = MassPlaneGP(config.massplane).fit(events["m_h1"], events["m_h2"])
    gp.sample(config.massplane.n_samples, seed=config.seed).to_parquet(run.massplane_samples)

    summary = {
        "kernel": gp.kernel,
        "n_events_outside_sr": gp.n_outside_sr,
        "predicted_sr_yield": gp.signal_region_yield(),
    }
    run.massplane_summary.write_text(json.dumps(summary, indent=2))
    log.info("predicted SR background yield: %.1f", summary["predicted_sr_yield"])
    return gp


def train_flows(config: Config) -> None:
    """Stage 2: train the flow ensemble; sample kinematics in the training region and SR."""
    run = RunDirectory(config.output_dir)
    run.create()
    save_config(config, run.config)

    masses = pd.read_parquet(run.massplane_samples)
    sr_masses = masses.loc[in_signal_region(masses["m_h1"], masses["m_h2"])]
    if sr_masses.empty:
        raise ValueError("none of the mass-plane samples lie in the signal region")
    events = _training_events(config)
    device = resolve_device(config.device)
    log.info(
        "%d training events, %d SR mass points, device %s",
        len(events),
        len(sr_masses),
        device,
    )

    def accept(features: pd.DataFrame) -> npt.NDArray[np.bool_]:
        return is_physical(features) & passes_kinematic_cuts(features, config.selection)

    histories = []
    for member in train_ensemble(events, config.flow, config.training, device, config.seed):
        member.model.save(run.model(member.index), extra={"seed": member.seed})
        for masses_in, path in (
            (events[CONTEXT], run.closure(member.index)),
            (sr_masses, run.signal_region(member.index)),
        ):
            sampled = member.model.sample(masses_in, accept=accept)
            reconstruct(sampled[FEATURES], sampled[CONTEXT]).to_parquet(path)
        histories.append(
            {
                "member": member.index,
                "seed": member.seed,
                "epochs": [record.to_dict() for record in member.history],
            }
        )

    run.training_history.write_text(json.dumps(histories, indent=2))


def evaluate(config: Config) -> dict[str, float]:
    """Stage 3: chi2/ndf of the closure, and the closure/SR plot."""
    run = RunDirectory(config.output_dir)
    events = _training_events(config)
    data = reconstruct(events[FEATURES], events[CONTEXT])
    closure = run.read_members("closure")
    sr_yield = json.loads(run.massplane_summary.read_text())["predicted_sr_yield"]

    chi2 = closure_chi2(data, closure)
    plot_closure(
        run.closure_plot,
        data,
        closure,
        run.read_members("sr"),
        sr_yield,
        chi2,
        config.training.region,
    )
    for column, value in chi2.items():
        log.info("closure chi2/ndf for %s: %.2f", column, value)
    log.info("wrote %s", run.closure_plot)
    return chi2


def run_all(config: Config) -> dict[str, float]:
    fit_massplane(config)
    train_flows(config)
    return evaluate(config)
