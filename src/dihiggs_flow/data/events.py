from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..config import SelectionConfig
from ..physics.kinematics import CONTEXT, FEATURES
from ..physics.regions import TRAINING_REGIONS, control_region_box

COLUMNS: list[str] = [*CONTEXT, *FEATURES, "ntag", "kinematic_region", "pass_vbf_sel"]


def read_events(path: str | Path) -> pd.DataFrame:
    """Read the columns the analysis needs from a parquet or HDF5 file."""
    path = Path(path)
    match path.suffix.lower():
        case ".parquet" | ".pq":
            events = pd.read_parquet(path)
        case ".h5" | ".hdf5" | ".hdf":
            table = pd.read_hdf(path)
            if not isinstance(table, pd.DataFrame):
                raise ValueError(f"{path}: expected a table, not a series")
            events = table
        case _:
            raise ValueError(f"{path}: expected a .parquet or .h5 file")

    missing = [c for c in COLUMNS if c not in events.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    return events[COLUMNS]


def select(events: pd.DataFrame, selection: SelectionConfig) -> pd.DataFrame:
    """Apply the b-tag, VBF and |delta eta| requirements."""
    mask = events["ntag"] == 2 if selection.ntag == 2 else events["ntag"] >= 4
    if selection.exclude_vbf:
        mask &= ~events["pass_vbf_sel"].astype(bool)
    mask &= passes_kinematic_cuts(events, selection)
    return events.loc[mask].reset_index(drop=True)


def passes_kinematic_cuts(
    features: pd.DataFrame, selection: SelectionConfig
) -> npt.NDArray[np.bool_]:
    """The part of the selection that depends on the flow features."""
    if selection.max_deta_hh is None:
        return np.ones(len(features), dtype=bool)
    deta = np.abs(features["eta_h1"].to_numpy() - features["eta_h2"].to_numpy())
    return deta < selection.max_deta_hh


def in_training_region(events: pd.DataFrame, region: str) -> pd.DataFrame:
    mask = events["kinematic_region"].isin([int(r) for r in TRAINING_REGIONS[region]])
    return events.loc[mask].reset_index(drop=True)


def in_mass_plane_box(events: pd.DataFrame) -> pd.DataFrame:
    """Events inside the rectangle that bounds the control region."""
    mask = control_region_box().contains(events["m_h1"], events["m_h2"])
    return events.loc[mask].reset_index(drop=True)
