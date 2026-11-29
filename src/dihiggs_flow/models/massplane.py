"""Based on code by Sean Joseph Gasiorowski (https://gitlab.cern.ch/sgasioro),
used with permission.
"""

import logging
from typing import Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from ..config import MassPlaneConfig
from ..physics.regions import MassBox, control_region_box, in_signal_region

log = logging.getLogger(__name__)

type Array = npt.NDArray[np.float64]


def _bin_centres(edges: Array) -> Array:
    return 0.5 * (edges[1:] + edges[:-1])


def _grid(x: Array, y: Array) -> Array:
    """All (x, y) pairs, x varying slowest, as an (len(x) * len(y), 2) array."""
    gx, gy = np.meshgrid(x, y, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()])


class MassPlaneGP:
    """Fit with :meth:`fit`, then :meth:`sample` and :meth:`signal_region_yield`."""

    def __init__(self, cfg: MassPlaneConfig, box: MassBox | None = None) -> None:
        self.cfg = cfg
        self.box = box or control_region_box()
        self.xedges = np.linspace(*self.box.m_h1, cfg.bins[0] + 1)
        self.yedges = np.linspace(*self.box.m_h2, cfg.bins[1] + 1)
        self._gpr: GaussianProcessRegressor | None = None
        self._mean = 0.0
        self._std = 1.0
        self.counts: Array | None = None  # histogram outside the SR
        self.n_outside_sr = 0

    @property
    def n_bins(self) -> tuple[int, int]:
        return len(self.xedges) - 1, len(self.yedges) - 1

    def _blinded_bins(self) -> npt.NDArray[np.bool_]:
        """Flattened mask: True for bins with any corner inside the signal region."""
        touches_sr = np.zeros(self.n_bins, dtype=bool)
        for xs in (self.xedges[:-1], self.xedges[1:]):
            for ys in (self.yedges[:-1], self.yedges[1:]):
                gx, gy = np.meshgrid(xs, ys, indexing="ij")
                touches_sr |= in_signal_region(gx, gy)
        return touches_sr.ravel()

    def fit(self, m_h1: npt.ArrayLike, m_h2: npt.ArrayLike) -> Self:
        """Fit to the events in the box; events inside the signal region are ignored."""
        x, y = np.asarray(m_h1, dtype=float), np.asarray(m_h2, dtype=float)
        keep = self.box.contains(x, y) & ~in_signal_region(x, y)
        counts = np.histogram2d(x[keep], y[keep], bins=[self.xedges, self.yedges])[0].ravel()
        used = ~self._blinded_bins()

        self._mean, self._std = float(counts[used].mean()), float(counts[used].std())
        if not self._std > 0:
            raise ValueError("the mass-plane histogram is empty or flat; cannot fit the GP")
        target = (counts[used] - self._mean) / self._std
        # Poisson variance per bin (at least 1, so empty bins keep a finite
        # noise), in the standardised units of the target.
        noise = np.maximum(counts[used], 1.0) / self._std**2

        kernel = RBF(
            length_scale=list(self.cfg.length_scale),
            length_scale_bounds=tuple(self.cfg.length_scale_bounds),
        )
        self._gpr = GaussianProcessRegressor(kernel=kernel, alpha=noise)
        self._gpr.fit(_grid(_bin_centres(self.xedges), _bin_centres(self.yedges))[used], target)
        log.info("mass-plane GP kernel after fit: %s", self._gpr.kernel_)

        self.counts = counts
        self.n_outside_sr = int(keep.sum())
        return self

    @property
    def kernel(self) -> str:
        return str(self._fitted().kernel_)

    def _fitted(self) -> GaussianProcessRegressor:
        if self._gpr is None:
            raise RuntimeError("MassPlaneGP used before fit()")
        return self._gpr

    def predict(self, points: Array, chunk_size: int = 10_000) -> Array:
        """Expected counts per histogram bin at ``points`` (N, 2), clipped at zero."""
        gpr = self._fitted()
        chunks = np.array_split(points, max(1, len(points) // chunk_size))
        predicted = np.concatenate([gpr.predict(c) for c in chunks])
        return np.clip(predicted * self._std + self._mean, 0.0, None)

    def sample(self, n: int, seed: int | None = None) -> pd.DataFrame:
        """Draw (m_h1, m_h2) points from the predicted density over the whole box.

        A bin is chosen in proportion to its predicted count; the point is then
        placed uniformly inside it.
        """
        rng = np.random.default_rng(seed)
        weights = self.predict(_grid(_bin_centres(self.xedges), _bin_centres(self.yedges)))
        if not weights.sum() > 0:
            raise ValueError("the GP predicts no events in the box")
        chosen = rng.choice(len(weights), size=n, p=weights / weights.sum())
        ix, iy = np.unravel_index(chosen, self.n_bins)
        return pd.DataFrame(
            {
                "m_h1": rng.uniform(self.xedges[ix], self.xedges[ix + 1]),
                "m_h2": rng.uniform(self.yedges[iy], self.yedges[iy + 1]),
            }
        )

    def signal_region_yield(self, subdivisions: int = 4) -> float:
        """Predicted number of background events in the signal region.

        The predicted density is integrated on a grid ``subdivisions`` times finer
        than the histogram to find the fractions inside and outside the SR; the
        observed count outside the SR sets the normalisation.
        """
        nx, ny = self.n_bins
        fine_x = np.linspace(*self.box.m_h1, nx * subdivisions + 1)
        fine_y = np.linspace(*self.box.m_h2, ny * subdivisions + 1)
        points = _grid(_bin_centres(fine_x), _bin_centres(fine_y))
        density = self.predict(points)
        inside = in_signal_region(points[:, 0], points[:, 1])
        return float(self.n_outside_sr * density[inside].sum() / density[~inside].sum())
