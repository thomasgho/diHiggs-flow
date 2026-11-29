from pathlib import Path

import pytest

from dihiggs_flow.config import Config, ConfigError, load_config, save_config

CONFIGS = Path(__file__).parent.parent / "configs"


def test_defaults_are_valid():
    assert load_config() == Config()


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(path):
    load_config(path)


def test_exponents_without_a_dot_are_read_as_floats():
    # PyYAML (YAML 1.1) reads "5e-3" as a string.
    config = load_config(None, ["training.lr=5e-3"])
    assert config.training.lr == pytest.approx(5e-3)


def test_overrides_reach_nested_sections():
    config = load_config(None, ["flow.hidden_dims=[8, 8]", "massplane.bins=[10, 12]"])
    assert config.flow.hidden_dims == [8, 8]
    assert config.massplane.bins == (10, 12)


@pytest.mark.parametrize(
    "override",
    [
        "training.epochz=3",  # unknown key
        "selection.ntag=3",  # unsupported b-tag category
        "training.region=SR",  # the signal region stays blinded
        "flow.type=planar",  # unknown flow
        "flow.order=cubic",
        "training.epochs=2.5",  # not an integer
        "flow.permute=1",  # not a boolean
        "massplane.bins=[10]",  # wrong length
        "training=5",  # section replaced by a value
        "no_equals_sign",
    ],
)
def test_invalid_settings_are_rejected(override):
    with pytest.raises(ConfigError):
        load_config(None, [override])


def test_save_and_load_round_trip(tmp_path):
    config = load_config(None, ["flow.num_transforms=4", "selection.max_deta_hh=null"])
    path = tmp_path / "config.yaml"
    save_config(config, path)
    assert load_config(path) == config
