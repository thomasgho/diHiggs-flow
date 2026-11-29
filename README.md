# diHiggs-flow

Data-driven background estimation for resolved di-Higgs (hh → 4b) searches with conditional normalizing flows. This is the code from my master's thesis, _Search for new physics through Higgs-pair production with the ATLAS experiment at the LHC_ (UCL, 2021).

<p align="center">
  <img src="docs/images/resolved.png" alt="Resolved di-Higgs production: hh → 4b" width="150">
</p>

## Method

In the resolved hh → 4b analysis, the signal region (SR) is a small area of the plane of the two Higgs-candidate masses (m<sub>h1</sub>, m<sub>h2</sub>), surrounded by validation (VR) and control (CR) regions. The background in the blinded SR is estimated in two parts:

1. **Mass plane.** A Gaussian process is fitted to the 2D histogram of (m<sub>h1</sub>, m<sub>h2</sub>) with every bin touching the SR removed. It interpolates the background into the SR, predicts the SR yield, and supplies candidate masses there.
2. **Kinematics.** A conditional normalizing flow learns p(kinematics | m<sub>h1</sub>, m<sub>h2</sub>) in the CR and VR. The kinematics are the candidates' log p<sub>T</sub>, η and log(π − Δφ<sub>hh</sub>). Sampling the flow at the GP masses inside the SR gives the SR background kinematics, from which m<sub>hh</sub>, |cos θ\*| and p<sub>T,hh</sub> are reconstructed.

An ensemble of flows, each trained on a bootstrap resample of the data, gives the uncertainty band.

## Installation

Python 3.12 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Add the `hdf5` extra (`pip install -e ".[hdf5]"`) to read HDF5 input. With `device: auto`, the code uses a CUDA GPU if the installed PyTorch build supports it and the CPU otherwise.

## Input data

The thesis used ATLAS data recorded in 2018, processed by the resolved hh → 4b analysis. These data are internal to the ATLAS collaboration and are not included here.

The code reads a parquet or HDF5 table with one row per event and these columns:

| column                   | meaning                                    |
| ------------------------ | ------------------------------------------ |
| `m_h1`, `m_h2`           | Higgs-candidate masses [GeV]               |
| `log_pT_h1`, `log_pT_h2` | log of the candidate p<sub>T</sub> [GeV]   |
| `eta_h1`, `eta_h2`       | candidate pseudorapidities                 |
| `log_dphi_hh`            | log(π − \|Δφ<sub>hh</sub>\|)               |
| `ntag`                   | number of b-tagged jets                    |
| `kinematic_region`       | 0 = SR, 1 = VR, 2 = CR, 3 = outside        |
| `pass_vbf_sel`           | whether the event passes the VBF selection |

## Usage

`configs/thesis.yaml` holds the settings used in the thesis. With `data` pointing at the event table, the whole analysis runs with

```bash
dihiggs-flow run -c configs/thesis.yaml
```

This fits the GP, trains the flow ensemble, and writes the closure and SR-prediction plot. The three stages can also be run one at a time: `dihiggs-flow massplane`, `dihiggs-flow train` and `dihiggs-flow evaluate`.

Every option is documented in [`config.py`](src/dihiggs_flow/config.py), and any of them can be overridden on the command line:

```bash
dihiggs-flow run -c configs/thesis.yaml --set data=/path/to/events.parquet --set training.epochs=50
```

### Choosing a flow

| `flow.type`             | transform                                          |
| ----------------------- | -------------------------------------------------- |
| `spline_autoregressive` | autoregressive rational spline flow (thesis model) |
| `affine_autoregressive` | masked autoregressive flow                         |
| `affine_coupling`       | RealNVP affine coupling                            |

`flow.num_transforms` and `flow.hidden_dims` set the size of the flow. For spline flows, `flow.count_bins`, `flow.bound` and `flow.order` set the spline. To add a flow type, decorate a builder function with `@register("name")` in [`models/flow.py`](src/dihiggs_flow/models/flow.py).

### Outputs

Each run writes the following to `output_dir`:

| file                        | contents                                                                         |
| --------------------------- | -------------------------------------------------------------------------------- |
| `config.yaml`               | the exact configuration used                                                     |
| `massplane.json`            | GP kernel and predicted SR yield                                                 |
| `massplane_samples.parquet` | (m<sub>h1</sub>, m<sub>h2</sub>) samples from the GP                             |
| `model_<i>.pt`              | flow weights and scalers of ensemble member _i_; load with `KinematicModel.load` |
| `closure_<i>.parquet`       | kinematics sampled at the training-region masses                                 |
| `sr_<i>.parquet`            | kinematics sampled at the GP masses inside the SR                                |
| `training_history.json`     | losses per epoch for every member                                                |
| `closure.png`               | closure and SR prediction, with χ²/ndf                                           |

## Code layout

```
src/dihiggs_flow/
├── config.py            configuration dataclasses and YAML loading
├── pipeline.py          the three stages and the run-directory layout
├── cli.py               command-line interface
├── runtime.py           device selection and seeding
├── physics/
│   ├── regions.py       SR / VR / CR definitions
│   └── kinematics.py    feature encoding and di-Higgs observables
├── data/
│   ├── events.py        reading and selecting events
│   └── scaling.py       standardisation
├── models/
│   ├── flow.py          conditional flows and the flow-type registry
│   ├── kinematic_model.py   flow plus scalers: sampling, saving, loading
│   └── massplane.py     mass-plane Gaussian process
├── training/
│   ├── trainer.py       training of one flow
│   └── ensemble.py      bootstrap ensemble
└── evaluation/
    ├── metrics.py       histograms and χ²/ndf
    └── plots.py         closure plots
```

## Development

```bash
pip install -e . --group dev
pre-commit install   # ruff on every commit
ruff check . && ruff format --check .
mypy
pytest
```

The tests check the kinematics against [`vector`](https://github.com/scikit-hep/vector). They also cover every flow type on CPU and GPU, GP blinding and configuration validation. The whole pipeline runs on generated toy events with the same columns as the real input.
