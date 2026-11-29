import json

import numpy as np
import pandas as pd

from dihiggs_flow import cli, pipeline
from dihiggs_flow.models.kinematic_model import KinematicModel


def test_pipeline_end_to_end(small_config):
    chi2 = pipeline.run_all(small_config)
    run = pipeline.RunDirectory(small_config.output_dir)

    for index in (1, 2):
        for path in (run.closure(index), run.signal_region(index)):
            table = pd.read_parquet(path)
            observables = table[["m_hh", "absCosThetaStar", "pT_hh"]].to_numpy()
            assert np.isfinite(observables).all()
            assert ((table["eta_h1"] - table["eta_h2"]).abs() < 1.5).all()
            assert table["dphi_hh"].between(0, np.pi).all()
        KinematicModel.load(run.model(index))

    assert run.closure_plot.exists()
    assert set(chi2) == {"m_hh", "absCosThetaStar", "pT_hh"}
    history = json.loads(run.training_history.read_text())
    assert [h["member"] for h in history] == [1, 2]


def test_cli(tmp_path, toy_file):
    overrides = [
        "data=" + toy_file,
        f"output_dir={tmp_path / 'run'}",
        "device=cpu",
        "selection.ntag=2",
        "massplane.bins=[15, 15]",
        "massplane.n_samples=3000",
        "flow.hidden_dims=[8]",
        "training.epochs=1",
        "training.bootstraps=1",
    ]
    argv = ["run"] + [arg for item in overrides for arg in ("--set", item)]
    assert cli.main(argv) == 0
    assert (tmp_path / "run" / "closure.png").exists()


def test_cli_reports_bad_config():
    assert cli.main(["run", "--set", "training.epochz=1"]) == 2
