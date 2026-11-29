"""Closure and signal-region plots."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .metrics import OBSERVABLES, Array, EnsembleHistogram, Observable, ensemble_histogram


def _draw_band(
    ax: Axes,
    edges: Array,
    hist: EnsembleHistogram,
    color: str,
    label: str,
    linestyle: str = "-",
) -> None:
    """Ensemble mean as a step line with a +-1 standard deviation band."""
    ax.stairs(hist.mean, edges, color=color, linestyle=linestyle, label=label)
    ax.fill_between(
        edges,
        np.append(hist.mean - hist.std, 0.0),
        np.append(hist.mean + hist.std, 0.0),
        step="post",
        color=color,
        alpha=0.25,
        linewidth=0,
    )


def plot_closure(
    path: str | Path,
    data: pd.DataFrame,
    closure: Sequence[pd.DataFrame],
    signal_region: Sequence[pd.DataFrame],
    signal_region_yield: float,
    chi2: Mapping[str, float],
    region: str,
    observables: Sequence[Observable] = OBSERVABLES,
) -> None:
    """Save a plot comparing data with the flow, plus the SR prediction.

    ``closure`` and ``signal_region`` hold one table per ensemble member. The
    closure is normalised to the number of data events and the SR prediction
    to ``signal_region_yield``.
    """
    fig = Figure(figsize=(5 * len(observables), 6))
    axes = fig.subplots(
        2,
        len(observables),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
        squeeze=False,
    )
    for (top, bottom), obs in zip(axes.T, observables, strict=True):
        edges = obs.binning.edges
        centres = 0.5 * (edges[1:] + edges[:-1])
        observed = obs.binning.histogram(data[obs.column].to_numpy())
        flow = ensemble_histogram(closure, obs.column, obs.binning, normalisation=len(data))
        prediction = ensemble_histogram(
            signal_region, obs.column, obs.binning, normalisation=signal_region_yield
        )

        top.errorbar(
            centres,
            observed,
            yerr=np.sqrt(observed),
            fmt="o",
            markersize=3,
            color="black",
            label=f"{region} data",
        )
        _draw_band(top, edges, flow, "tab:orange", f"{region} flow")
        _draw_band(top, edges, prediction, "tab:blue", "SR prediction", linestyle="--")
        top.set_xlim(edges[0], edges[-1])
        top.set_ylabel("events / bin")
        top.tick_params(labelbottom=False)
        top.legend(title=rf"$\chi^2$/ndf = {chi2[obs.column]:.2f}", fontsize="small")

        filled = flow.mean > 0
        ratio = np.divide(observed, flow.mean, out=np.full_like(observed, np.nan), where=filled)
        error = np.divide(np.sqrt(observed), flow.mean, out=np.zeros_like(observed), where=filled)
        bottom.errorbar(centres, ratio, yerr=error, fmt="o", markersize=2, color="black")
        bottom.axhline(1.0, color="tab:orange", linewidth=1)
        bottom.set_xlim(edges[0], edges[-1])
        bottom.set_ylim(0.5, 1.5)
        bottom.set_xlabel(obs.label)
        bottom.set_ylabel("data / flow")

    fig.savefig(path, dpi=150, bbox_inches="tight")
