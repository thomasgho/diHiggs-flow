import dataclasses
import types
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .physics.regions import TRAINING_REGIONS


class ConfigError(ValueError):
    """Raised for invalid configuration files or values."""


@dataclass
class SelectionConfig:
    """Event selection shared by the mass-plane and kinematic models."""

    ntag: int = 4  # 2: exactly two b-tags; 4: at least four
    exclude_vbf: bool = True  # drop events passing the VBF selection
    max_deta_hh: float | None = 1.5  # |eta_h1 - eta_h2| upper cut; null disables it

    def __post_init__(self) -> None:
        if self.ntag not in (2, 4):
            raise ConfigError("selection.ntag must be 2 or 4")
        if self.max_deta_hh is not None and self.max_deta_hh <= 0:
            raise ConfigError("selection.max_deta_hh must be positive or null")


@dataclass
class MassPlaneConfig:
    """Gaussian process fitted to the (m_h1, m_h2) histogram."""

    bins: tuple[int, int] = (50, 50)
    length_scale: tuple[float, float] = (50.0, 50.0)
    length_scale_bounds: tuple[float, float] = (20.0, 150.0)
    n_samples: int = 100_000  # (m_h1, m_h2) points drawn from the fitted GP

    def __post_init__(self) -> None:
        if min(self.bins) < 2:
            raise ConfigError("massplane.bins must be at least 2 in each direction")
        if self.n_samples < 1:
            raise ConfigError("massplane.n_samples must be positive")


@dataclass
class FlowConfig:
    """Architecture of the conditional normalizing flow."""

    type: str = "spline_autoregressive"
    num_transforms: int = 2
    hidden_dims: list[int] = field(default_factory=lambda: [20] * 5)
    permute: bool = True  # reverse the feature order between transforms
    count_bins: int = 10  # spline flows only
    bound: float = 3.0  # spline flows only: tail bound in standardised units
    order: str = "linear"  # spline flows only: linear or quadratic

    def __post_init__(self) -> None:
        # Imported here because the flow module depends on this one.
        from .models.flow import FLOW_BUILDERS

        if self.type not in FLOW_BUILDERS:
            raise ConfigError(f"flow.type must be one of: {', '.join(sorted(FLOW_BUILDERS))}")
        if self.num_transforms < 1:
            raise ConfigError("flow.num_transforms must be at least 1")
        if not self.hidden_dims or min(self.hidden_dims) < 1:
            raise ConfigError("flow.hidden_dims must be a non-empty list of positive sizes")
        if self.count_bins < 2:
            raise ConfigError("flow.count_bins must be at least 2")
        if self.bound <= 0:
            raise ConfigError("flow.bound must be positive")
        if self.order not in ("linear", "quadratic"):
            raise ConfigError("flow.order must be linear or quadratic")


@dataclass
class TrainingConfig:
    region: str = "CRVR"  # where the flow is trained: CR, VR or CRVR (never the SR)
    batch_size: int = 4096
    epochs: int = 25
    lr: float = 5e-3
    weight_decay: float = 1e-5
    val_fraction: float = 0.1  # held out to select the best epoch
    bootstraps: int = 25  # ensemble size
    resample: bool = True  # train each member on a bootstrap resample
    max_retries: int = 5  # retries for a member whose loss becomes non-finite
    log_every: int = 10  # batches between progress messages; 0 for per-epoch only

    def __post_init__(self) -> None:
        if self.region not in TRAINING_REGIONS:
            raise ConfigError(
                f"training.region must be one of: {', '.join(sorted(TRAINING_REGIONS))}"
            )
        if self.batch_size < 1 or self.epochs < 1 or self.bootstraps < 1:
            raise ConfigError("training.batch_size, epochs and bootstraps must be positive")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ConfigError("training.val_fraction must be in [0, 1)")
        if self.lr <= 0:
            raise ConfigError("training.lr must be positive")
        if self.weight_decay < 0 or self.max_retries < 0 or self.log_every < 0:
            raise ConfigError("training.weight_decay, max_retries and log_every must be >= 0")


@dataclass
class Config:
    data: str = "data/events.parquet"  # parquet or HDF5 event table
    output_dir: str = "runs/default"
    seed: int = 0
    device: str = "auto"  # auto, cpu, cuda or cuda:N
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    massplane: MassPlaneConfig = field(default_factory=MassPlaneConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        plain: dict[str, Any] = _plain(dataclasses.asdict(self))
        return plain


# --------------------------------------------------------------------------
# loading and saving


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    """Read ``path`` (or use the defaults) and apply ``section.key=value`` overrides."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping at the top level")
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ConfigError(f"override {override!r} must look like key=value")
        _set_nested(raw, key.strip().split("."), yaml.safe_load(value))
    return _from_mapping(Config, raw, prefix="")


def save_config(config: Config, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))


def _set_nested(tree: dict[str, Any], keys: list[str], value: Any) -> None:
    for key in keys[:-1]:
        tree = tree.setdefault(key, {})
        if not isinstance(tree, dict):
            raise ConfigError(f"cannot override inside non-section {key!r}")
    tree[keys[-1]] = value


def _from_mapping[T](cls: type[T], values: Any, prefix: str) -> T:
    if not isinstance(values, Mapping):
        raise ConfigError(f"{prefix.rstrip('.') or 'config'} must be a section")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(values) - names)
    if unknown:
        raise ConfigError(f"unknown config key(s): {', '.join(prefix + k for k in unknown)}")
    kwargs = {k: _convert(v, hints[k], prefix + k) for k, v in values.items()}
    return cls(**kwargs)


def _convert(value: Any, hint: Any, key: str) -> Any:
    """Check ``value`` against the type ``hint``, converting where unambiguous."""
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return _from_mapping(hint, value, key + ".")

    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):  # X | None
        if value is None:
            return None
        (inner,) = [a for a in args if a is not type(None)]
        return _convert(value, inner, key)
    if origin in (list, tuple):
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{key} must be a list")
        if origin is tuple:
            if len(value) != len(args):
                raise ConfigError(f"{key} must have {len(args)} entries")
            return tuple(_convert(v, a, key) for v, a in zip(value, args, strict=True))
        return [_convert(v, args[0], key) for v in value]

    if hint is bool and isinstance(value, bool):
        return value
    if hint is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if hint is float and not isinstance(value, bool):
        # YAML 1.1 reads exponents without a dot (``5e-3``) as strings.
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    if hint is str and isinstance(value, str):
        return value
    raise ConfigError(f"{key} must be of type {hint.__name__}, got {value!r}")


def _plain(value: Any) -> Any:
    """Tuples -> lists so the YAML output is portable."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value
