import logging
from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd
import torch

from ..config import FlowConfig, TrainingConfig
from ..models.kinematic_model import KinematicModel
from ..runtime import seed_everything
from .trainer import EpochRecord, FlowTrainer, NonFiniteLossError

log = logging.getLogger(__name__)


@dataclass
class EnsembleMember:
    index: int  # 1-based
    seed: int
    model: KinematicModel
    history: list[EpochRecord]


def _member_seed(base_seed: int, index: int, attempt: int) -> int:
    return base_seed + index + 1000 * attempt


def train_ensemble(
    events: pd.DataFrame,
    flow_cfg: FlowConfig,
    training_cfg: TrainingConfig,
    device: torch.device,
    base_seed: int = 0,
) -> Iterator[EnsembleMember]:
    """Train ``training_cfg.bootstraps`` models on ``events``, yielding each when done.

    All members share the standardisation fitted on the full ``events``, so
    their outputs are directly comparable. A member whose loss becomes
    non-finite is retrained with a new seed, at most ``max_retries`` times.
    """
    reference = KinematicModel.create(flow_cfg, events).to(device)
    x_all, c_all = reference.tensors(events)

    for index in range(1, training_cfg.bootstraps + 1):
        label = f"member {index}/{training_cfg.bootstraps}: "
        for attempt in range(training_cfg.max_retries + 1):
            seed = _member_seed(base_seed, index, attempt)
            seed_everything(seed)
            if training_cfg.resample:
                idx = torch.randint(len(x_all), (len(x_all),), device=device)
                x, c = x_all[idx], c_all[idx]
            else:
                x, c = x_all, c_all

            model = reference.reinitialized()
            try:
                history = FlowTrainer(training_cfg, label).fit(model.flow, x, c)
            except NonFiniteLossError as error:
                log.warning("%s; retrying with a new seed", error)
                continue
            yield EnsembleMember(index, seed, model, history)
            break
        else:
            raise RuntimeError(
                f"{label}loss was not finite in {training_cfg.max_retries + 1} attempts"
            )
