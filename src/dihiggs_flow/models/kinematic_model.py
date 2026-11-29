import dataclasses
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from ..config import FlowConfig
from ..data.scaling import Standardizer
from ..physics.kinematics import CONTEXT, FEATURES
from .flow import ConditionalFlow

log = logging.getLogger(__name__)

# Decides which sampled feature rows are kept; rejected rows are redrawn.
type AcceptFn = Callable[[pd.DataFrame], npt.NDArray[np.bool_]]


class KinematicModel:
    def __init__(
        self,
        flow: ConditionalFlow,
        flow_config: FlowConfig,
        feature_scaler: Standardizer,
        context_scaler: Standardizer,
    ) -> None:
        self.flow = flow
        self.flow_config = flow_config
        self.feature_scaler = feature_scaler
        self.context_scaler = context_scaler

    @classmethod
    def create(cls, cfg: FlowConfig, events: pd.DataFrame) -> Self:
        """Untrained model whose scalers are fitted to ``events``."""
        return cls(
            ConditionalFlow(len(FEATURES), len(CONTEXT), cfg),
            cfg,
            Standardizer.from_data(events[FEATURES].to_numpy()),
            Standardizer.from_data(events[CONTEXT].to_numpy()),
        )

    def reinitialized(self) -> Self:
        """A new untrained model with the same scalers, on the same device."""
        flow = ConditionalFlow(len(FEATURES), len(CONTEXT), self.flow_config)
        return type(self)(
            flow.to(self.device),
            self.flow_config,
            self.feature_scaler,
            self.context_scaler,
        )

    @property
    def device(self) -> torch.device:
        return self.flow.base_loc.device

    def to(self, device: torch.device) -> Self:
        self.flow.to(device)
        return self

    def tensors(self, events: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardised (features, context) tensors on the model's device."""
        x = self.feature_scaler.transform(events[FEATURES].to_numpy())
        c = self.context_scaler.transform(events[CONTEXT].to_numpy())
        return self._tensor(x), self._tensor(c)

    def _tensor(self, array: npt.NDArray[np.float64]) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _sample_features(self, context: torch.Tensor) -> pd.DataFrame:
        z = self.flow.sample(context).cpu().numpy()
        return pd.DataFrame(self.feature_scaler.inverse_transform(z), columns=FEATURES)

    def sample(
        self,
        masses: pd.DataFrame,
        accept: AcceptFn | None = None,
        max_rounds: int = 100,
    ) -> pd.DataFrame:
        """Sample features for each row of ``masses`` (columns m_h1, m_h2).

        Rows rejected by ``accept`` are redrawn, which samples the flow
        restricted to the accepted phase space. Rows still rejected after
        ``max_rounds`` redraws are dropped. Returns the features together
        with the masses they were drawn for.
        """
        masses = masses[CONTEXT].reset_index(drop=True)
        context = self._tensor(self.context_scaler.transform(masses.to_numpy()))
        features = self._sample_features(context)

        if accept is None:
            return pd.concat([features, masses], axis=1)

        pending = np.flatnonzero(~accept(features))
        for _ in range(max_rounds):
            if not len(pending):
                break
            redraw = self._sample_features(context[torch.as_tensor(pending, device=self.device)])
            redraw.index = pd.Index(pending)
            features.loc[pending] = redraw
            pending = pending[~accept(redraw)]

        if len(pending):
            log.warning(
                "dropping %d of %d samples rejected %d times",
                len(pending),
                len(features),
                max_rounds + 1,
            )
        keep = np.ones(len(features), dtype=bool)
        keep[pending] = False
        return pd.concat([features[keep], masses[keep]], axis=1).reset_index(drop=True)

    # ------------------------------------------------------------------ files

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        torch.save(
            {
                "flow_config": dataclasses.asdict(self.flow_config),
                "state_dict": self.flow.state_dict(),
                "feature_scaler": self.feature_scaler.state_dict(),
                "context_scaler": self.context_scaler.state_dict(),
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> tuple[Self, dict[str, Any]]:
        """Load a saved model; also returns the ``extra`` dict stored with it."""
        # The checkpoint holds only tensors and plain Python values.
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        cfg = FlowConfig(**checkpoint["flow_config"])
        flow = ConditionalFlow(len(FEATURES), len(CONTEXT), cfg)
        flow.load_state_dict(checkpoint["state_dict"])
        model = cls(
            flow.to(device).eval(),
            cfg,
            Standardizer.from_state_dict(checkpoint["feature_scaler"]),
            Standardizer.from_state_dict(checkpoint["context_scaler"]),
        )
        return model, checkpoint["extra"]
