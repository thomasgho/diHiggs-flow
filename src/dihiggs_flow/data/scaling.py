from typing import Self

import numpy as np
import numpy.typing as npt


class Standardizer:
    """Shift and scale each column to zero mean and unit variance.

    Create one from data with :meth:`from_data`, or restore a saved one with
    :meth:`from_state_dict`.
    """

    def __init__(self, mean: npt.ArrayLike, std: npt.ArrayLike) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)

    @classmethod
    def from_data(cls, x: npt.ArrayLike) -> Self:
        data = np.asarray(x, dtype=np.float64)
        std = data.std(axis=0)
        return cls(data.mean(axis=0), np.where(std > 0, std, 1.0))

    def transform(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def inverse_transform(self, z: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(z, dtype=np.float64) * self.std + self.mean

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, list[float]]) -> Self:
        return cls(state["mean"], state["std"])
