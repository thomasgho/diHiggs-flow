import copy
import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch

from ..config import TrainingConfig
from ..models.flow import ConditionalFlow

log = logging.getLogger(__name__)

type Pair = tuple[torch.Tensor, torch.Tensor]


class NonFiniteLossError(RuntimeError):
    """The loss became NaN or infinite; training should restart."""


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float | None = None

    @property
    def monitored_loss(self) -> float:
        return self.train_loss if self.val_loss is None else self.val_loss

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split(x: torch.Tensor, c: torch.Tensor, val_fraction: float) -> tuple[Pair, Pair]:
    order = torch.randperm(len(x), device=x.device)
    n_val = round(val_fraction * len(x))
    val, train = order[:n_val], order[n_val:]
    return (x[train], c[train]), (x[val], c[val])


def _mean_nll(flow: ConditionalFlow, x: torch.Tensor, c: torch.Tensor, batch_size: int) -> float:
    flow.eval()
    with torch.no_grad():
        total = sum(
            -flow.log_prob(xb, cb).sum().item()
            for xb, cb in zip(torch.split(x, batch_size), torch.split(c, batch_size), strict=True)
        )
    return total / len(x)


class FlowTrainer:
    """Trains a flow with AdamW and keeps the weights of the best epoch.

    The best epoch is the one with the lowest validation loss, or the lowest
    training loss when ``val_fraction`` is 0.
    """

    def __init__(self, cfg: TrainingConfig, label: str = "") -> None:
        self.cfg = cfg
        self.label = label

    def fit(self, flow: ConditionalFlow, x: torch.Tensor, c: torch.Tensor) -> list[EpochRecord]:
        """Train ``flow`` in place on standardised features ``x`` and context ``c``."""
        (x_train, c_train), (x_val, c_val) = _split(x, c, self.cfg.val_fraction)
        optimizer = torch.optim.AdamW(
            flow.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        history: list[EpochRecord] = []
        best_state = copy.deepcopy(flow.state_dict())
        best_loss = math.inf

        for epoch in range(1, self.cfg.epochs + 1):
            train_loss = self._train_epoch(flow, optimizer, x_train, c_train, epoch)
            val_loss = _mean_nll(flow, x_val, c_val, self.cfg.batch_size) if len(x_val) else None
            record = EpochRecord(epoch, train_loss, val_loss)
            history.append(record)
            log.info(
                "%sepoch %d: train loss %.4f%s",
                self.label,
                epoch,
                train_loss,
                "" if val_loss is None else f", validation loss {val_loss:.4f}",
            )
            if not math.isfinite(record.monitored_loss):
                raise NonFiniteLossError(f"{self.label}epoch {epoch}: loss is not finite")
            if record.monitored_loss < best_loss:
                best_loss = record.monitored_loss
                best_state = copy.deepcopy(flow.state_dict())

        flow.load_state_dict(best_state)
        flow.eval()
        return history

    def _train_epoch(
        self,
        flow: ConditionalFlow,
        optimizer: torch.optim.Optimizer,
        x: torch.Tensor,
        c: torch.Tensor,
        epoch: int,
    ) -> float:
        flow.train()
        batches = torch.split(torch.randperm(len(x), device=x.device), self.cfg.batch_size)
        total = 0.0
        since_last_log = 0.0
        for step, idx in enumerate(batches, start=1):
            optimizer.zero_grad()
            loss = -flow.log_prob(x[idx], c[idx]).mean()
            if not torch.isfinite(loss):
                raise NonFiniteLossError(
                    f"{self.label}epoch {epoch}, batch {step}: loss is {loss.item()}"
                )
            loss.backward()
            optimizer.step()

            total += loss.item() * len(idx)
            since_last_log += loss.item()
            if self.cfg.log_every and step % self.cfg.log_every == 0:
                log.info(
                    "%sepoch %d [%d/%d]: train loss %.4f",
                    self.label,
                    epoch,
                    step,
                    len(batches),
                    since_last_log / self.cfg.log_every,
                )
                since_last_log = 0.0
        return total / len(x)
