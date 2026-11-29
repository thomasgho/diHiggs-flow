import enum
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

SR_CENTRE = (120.0, 110.0)
SR_CUT = 1.6

VR_CENTRE_SCALE = 1.03
VR_RADIUS = 30.0

CR_CENTRE_SCALE = 1.05
CR_RADIUS = 45.0

type Mask = npt.NDArray[np.bool_]


class Region(enum.IntEnum):
    """Values of the ``kinematic_region`` column."""

    SR = 0
    VR = 1
    CR = 2
    OUTSIDE = 3


TRAINING_REGIONS: dict[str, tuple[Region, ...]] = {
    "CR": (Region.CR,),
    "VR": (Region.VR,),
    "CRVR": (Region.CR, Region.VR),
}


class MassBox(NamedTuple):
    """Rectangle in the (m_h1, m_h2) plane."""

    m_h1: tuple[float, float]
    m_h2: tuple[float, float]

    def contains(self, m_h1: npt.ArrayLike, m_h2: npt.ArrayLike) -> Mask:
        x, y = np.asarray(m_h1), np.asarray(m_h2)
        return (x > self.m_h1[0]) & (x < self.m_h1[1]) & (y > self.m_h2[0]) & (y < self.m_h2[1])


def x_hh(m_h1: npt.ArrayLike, m_h2: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Signal-region discriminant; the SR is ``x_hh < SR_CUT``."""
    x = np.asarray(m_h1, dtype=float)
    y = np.asarray(m_h2, dtype=float)
    return np.hypot((x - SR_CENTRE[0]) / (0.1 * x), (y - SR_CENTRE[1]) / (0.1 * y))


def in_signal_region(m_h1: npt.ArrayLike, m_h2: npt.ArrayLike) -> Mask:
    return x_hh(m_h1, m_h2) < SR_CUT


def _distance_to_shifted_centre(
    m_h1: npt.ArrayLike, m_h2: npt.ArrayLike, scale: float
) -> npt.NDArray[np.float64]:
    return np.hypot(
        np.asarray(m_h1, dtype=float) - scale * SR_CENTRE[0],
        np.asarray(m_h2, dtype=float) - scale * SR_CENTRE[1],
    )


def classify(m_h1: npt.ArrayLike, m_h2: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Assign each (m_h1, m_h2) pair to a :class:`Region`."""
    sr = in_signal_region(m_h1, m_h2)
    vr = ~sr & (_distance_to_shifted_centre(m_h1, m_h2, VR_CENTRE_SCALE) < VR_RADIUS)
    cr = ~sr & ~vr & (_distance_to_shifted_centre(m_h1, m_h2, CR_CENTRE_SCALE) < CR_RADIUS)
    regions = np.full(sr.shape, Region.OUTSIDE, dtype=np.int64)
    regions[cr] = Region.CR
    regions[vr] = Region.VR
    regions[sr] = Region.SR
    return regions


def control_region_box() -> MassBox:
    """Smallest rectangle containing the control region (and hence SR and VR)."""
    c1 = CR_CENTRE_SCALE * SR_CENTRE[0]
    c2 = CR_CENTRE_SCALE * SR_CENTRE[1]
    return MassBox((c1 - CR_RADIUS, c1 + CR_RADIUS), (c2 - CR_RADIUS, c2 + CR_RADIUS))
