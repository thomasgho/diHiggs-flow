import pandas as pd
import pytest

from dihiggs_flow.config import Config, load_config
from toy_events import generate


@pytest.fixture(scope="session")
def toy_events() -> pd.DataFrame:
    return generate(40000, seed=1)


@pytest.fixture(scope="session")
def toy_file(tmp_path_factory, toy_events) -> str:
    path = tmp_path_factory.mktemp("data") / "toy.parquet"
    toy_events.to_parquet(path)
    return str(path)


@pytest.fixture
def small_config(tmp_path, toy_file) -> Config:
    """A configuration that runs the whole pipeline on CPU in seconds."""
    return load_config(
        None,
        [
            f"data={toy_file}",
            f"output_dir={tmp_path / 'run'}",
            "device=cpu",
            "selection.ntag=2",
            "massplane.bins=[20, 20]",
            "massplane.n_samples=5000",
            "flow.hidden_dims=[16, 16]",
            "flow.count_bins=4",
            "training.epochs=2",
            "training.bootstraps=2",
            "training.batch_size=1024",
            "training.log_every=0",
        ],
    )
