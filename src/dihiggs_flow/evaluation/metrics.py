from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

type Array = npt.NDArray[np.float64]


class Binning(NamedTuple):
    bins: int
    low: float
    high: float

    @property
    def edges(self) -> Array:
        return np.linspace(self.low, self.high, self.bins + 1)

    def histogram(self, values: npt.ArrayLike) -> Array:
        return np.histogram(np.asarray(values, dtype=float), bins=self.edges)[0].astype(float)


class Observable(NamedTuple):
    column: str
    label: str  # axis label (matplotlib mathtext)
    binning: Binning


OBSERVABLES: tuple[Observable, ...] = (
    Observable("m_hh", r"$m_{hh}$ [GeV]", Binning(50, 200.0, 1000.0)),
    Observable("absCosThetaStar", r"$|\cos\theta^*|$", Binning(50, 0.0, 1.0)),
    Observable("pT_hh", r"$p_{T,hh}$ [GeV]", Binning(50, 0.0, 300.0)),
)


class EnsembleHistogram(NamedTuple):
    mean: Array
    std: Array


def ensemble_histogram(
    members: Sequence[pd.DataFrame],
    column: str,
    binning: Binning,
    normalisation: float | None = None,
) -> EnsembleHistogram:
    """Bin-by-bin mean and standard deviation of ``column`` over the ensemble.

    With ``normalisation``, each member's histogram is first scaled to that
    total number of events (counting events outside the binning range too).
    """
    hists = []
    for member in members:
        hist = binning.histogram(member[column].to_numpy())
        if normalisation is not None:
            hist *= normalisation / len(member)
        hists.append(hist)
    stacked = np.stack(hists)
    std = stacked.std(axis=0, ddof=1) if len(hists) > 1 else np.zeros(binning.bins)
    return EnsembleHistogram(stacked.mean(axis=0), std)


def chi2_ndf(observed: Array, predicted: Array, predicted_std: Array) -> tuple[float, int]:
    """Shape comparison of observed counts with a prediction; returns (chi2/ndf, ndf).

    The prediction is scaled to the observed total, which uses up one degree
    of freedom. The variance per bin is the Poisson variance of the observed
    count plus the (scaled) ensemble variance; bins with no observed events
    are skipped.
    """
    scale = float(observed.sum() / predicted.sum()) if predicted.sum() > 0 else 1.0
    predicted, predicted_std = predicted * scale, predicted_std * scale
    used = observed > 0
    ndf = int(used.sum()) - 1
    if ndf < 1:
        raise ValueError("too few populated bins for a chi2 test")
    variance = observed[used] + predicted_std[used] ** 2
    chi2 = float(np.sum((observed[used] - predicted[used]) ** 2 / variance))
    return chi2 / ndf, ndf


def closure_chi2(
    data: pd.DataFrame,
    closure: Sequence[pd.DataFrame],
    observables: Sequence[Observable] = OBSERVABLES,
) -> dict[str, float]:
    """chi2/ndf between data and the flow ensemble, for each observable."""
    result = {}
    for obs in observables:
        observed = obs.binning.histogram(data[obs.column].to_numpy())
        flow = ensemble_histogram(closure, obs.column, obs.binning, normalisation=len(data))
        result[obs.column] = chi2_ndf(observed, flow.mean, flow.std)[0]
    return result
