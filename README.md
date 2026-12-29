# MedEquipGuard

Predictive maintenance and fault-risk scoring prototype for clinical and laboratory equipment using **Python (`NumPy`, `pandas`, `scikit-learn`)** for model development and **Go** for lightweight inference serving, with verified numerical parity between scikit-learn and Go.

## Architecture Overview

MedEquipGuard splits responsibilities across two programming languages:

- **Python ML Pipeline (`ml/`)**: Loads and normalizes C-MAPSS training and test telemetry (with optional `RUL_*.txt` ground-truth alignment), validates sensor columns, engineers per-entity rolling and delta features, compares baseline and ensemble classifiers, exports Go-compatible model artifacts, generates deterministic scikit-learn parity fixtures, and renders diagnostic/parity plots (`ml/visualise.py`).
- **Go Inference Service (`cmd/server/`)**: Loads the exported model artifact at startup and exposes `GET /health` and `POST /predict` for low-overhead fault-risk scoring, verified against scikit-learn via parity tests.

```mermaid
flowchart LR
    subgraph PublicData["Public Sensor Dataset"]
        D["NASA C-MAPSS FD001<br/>(train_FD001.txt, test_FD001.txt, RUL_FD001.txt)"]
    end

    subgraph PythonML["Python Training Pipeline (ml/)"]
        P["Ingest, Validate & RUL<br/>(prepare_data.py)"]
        F["Feature Engineering<br/>(features.py)"]
        T["Train, Export, Fixture & Plots<br/>(train.py, export_model.py, generate_parity_fixture.py, visualise.py)"]
        A["Exported Artifact<br/>(artifacts/model.json)"]
    end

    subgraph GoService["Go Inference Service (cmd/server/)"]
        API["HTTP Scoring API<br/>(POST /predict, GET /health)"]
        ENG["Model Scorer<br/>(cmd/server/main.go)"]
    end

    D --> P --> F --> T --> A
    A -.->|"loaded on startup"| ENG
    API --> ENG --> API

```

## Request & Scoring Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client / Monitoring Script
    participant GoAPI as Go Scoring Service
    participant Scorer as Go Model Scorer

    Client->>GoAPI: POST /predict (entity_id + 12 engineered features)
    GoAPI->>GoAPI: Validate JSON payload & required feature keys
    GoAPI->>Scorer: Compute fault-risk probability
    Scorer-->>GoAPI: Risk score [0.0 - 1.0] & alert flag
    GoAPI-->>Client: 200 OK { entity_id, fault_probability, alert, threshold, model_version }

```

## Dataset & RUL Alignment

* **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation (`FD001` — `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`)
* **Source:** NASA Prognostics Center of Excellence (PCoE) / `CMAPSSData.zip`
* Dataset page: [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
* Direct download: [CMAPSSData.zip resource](https://data.nasa.gov/docs/legacy/CMAPSSData.zip)
* Mirror: [Kaggle — NASA Turbofan Engine Degradation Simulation](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation/code)


* **Training RUL:** `max_cycle - cycle` per unit
* **Test RUL Alignment:** When `--rul-file` is provided, computes `terminal_rul + (max_cycle - cycle)` per unit and fails fast on row-count mismatches or missing unit ground truth
* **Sensor Validation:** Checks required metadata (`unit_id`, `cycle`) and sensor columns (`sensor_1`–`sensor_3` by default) for presence, numeric coercion, and finiteness
* **Feature Compatibility:** `ml/features.py` normalizes `cycle` to `cycle_or_step` when needed so both raw/processed CSVs and scoring scripts work consistently
* **Target Definition:** `target_fault = 1` when remaining useful life (RUL) is within `--fault-horizon` cycles (default `20`)
* **Data Hygiene:** Keeps raw and processed CSVs in `data/raw/` and `data/processed/`

## Project Layout

```text
medequip-guard/
├── README.md
├── Makefile                # Automation for data fetch/prep, plots, parity, tests, scoring, Docker
├── pyproject.toml          # pytest pythonpath/testpaths config
├── go.mod                  # module MedEquipGuard
├── Dockerfile
├── scripts/
│   └── fetch_cmapss.sh     # Downloads and extracts CMAPSSData.zip into data/raw/
├── ml/
│   ├── __init__.py
│   ├── requirements.txt
│   ├── prepare_data.py     # Loads & validates C-MAPSS train/test + RUL ground truth
│   ├── features.py         # Single source of truth for rolling & delta features
│   ├── train.py            # Group split & baseline vs. HGB evaluation
│   ├── export_model.py     # Exports LogisticRegression artifact for Go
│   ├── generate_parity_fixture.py
│   ├── visualise.py        # Trajectory, correlation, calibration, PR, CM & parity plots
│   ├── score_cycle.py      # CLI scorer for /predict endpoint checks
│   └── tests/
│       ├── test_prepare_data.py
│       └── test_pipeline.py
├── cmd/
│   └── server/
│       ├── main.go         # Go HTTP server & inference handler
│       ├── main_test.go
│       └── testdata/
│           └── parity_fixture.json
├── data/
│   ├── raw/                # train_FD001.txt, test_FD001.txt, RUL_FD001.txt (gitignored)
│   └── processed/          # features.csv, test_features.csv (gitignored)
└── artifacts/              # Generated model.json, metrics.json & plots/ (gitignored)

```

## Setup, Run, and Testing

### 1. Python Dependencies & Dataset (`FD001`)

This project uses system `python3` and `pytest` by default in the `Makefile` (override `PYTHON` or `PYTEST` if you use a dedicated virtualenv).

#### Prerequisites

* Ubuntu 24.04
* `make` (GNU Make for running repository targets)
* `jq` (required by `make health`, `make score-cycle`, and `make score-entity` to format JSON responses)
* `curl` or `wget`, plus `unzip` (required by `make fetch-data` / `scripts/fetch_cmapss.sh`)
* `python3` and `pytest`
* `golang` 1.27

#### Environment Setup

Install `make`, `jq`, and archive utilities, then verify your CLI tools first so the `Makefile` recipes work without JSON formatting errors:

```bash
sudo apt-get update
sudo apt-get install -y make jq unzip curl python3-pip python3-pytest

# Verify Go, Python, Make, and jq
go version
python3 --version
make --version
jq --version

# Install Python ML dependencies
python3 -m pip install -r ml/requirements.txt

```

> If you prefer an isolated Python environment, keep `venv` outside the default `Makefile` path or run with `PYTHON=.venv/bin/python PYTEST=.venv/bin/pytest`.

#### Dataset Preparation & Feature Extraction

```bash
# Download and extract CMAPSSData.zip, copying FD001 files to data/raw/
make fetch-data

# Training features
make prepare-data

# Held-out test features with RUL ground truth
PYTHONPATH=. python3 -m ml.prepare_data \
  --input data/raw/test_FD001.txt \
  --rul-file data/raw/RUL_FD001.txt \
  --output data/processed/test_features.csv \
  --fault-horizon 20

```

If NASA's direct download requires interactive auth or is temporarily unreachable, download `CMAPSSData.zip` manually from the [Kaggle mirror](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation/code) or [NASA dataset page](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), place it at `/tmp/cmapss/CMAPSSData.zip`, and run `CMAPSS_URL=file:///tmp/cmapss/CMAPSSData.zip make fetch-data`.

### 2. Train, Export Artifact, Verify Parity & Generate Plots

```bash
make export-model
make parity-fixture test-parity
make plots ENTITY_ID=ENG-041

```

`make plots` writes diagnostic charts to `PLOTS_DIR` (default `artifacts/plots`):

* `trajectory_<ENTITY_ID>.png` — per-sensor curves and fault-horizon shading
* `feature_correlation.png` — engineered feature correlation heatmap
* `sensor_by_fault.png` — raw sensor boxplots grouped by `target_fault`
* `pr_curves.png` — group-split Precision-Recall comparison (`LogReg` vs. `HistGB`)
* `calibration.png` — probability reliability curves
* `confusion_matrix.png` — `LogReg` confusion matrix at the exported threshold
* `parity_residuals.png` — scatter and histogram of `artifact_scorer - expected_prob` (or explicit Go vs. reference probabilities) from `parity_fixture.json`

Reference `FD001` 80/20 group-split results (`fault_horizon=20`):

* `logreg_baseline` (exported to Go): PR-AUC `0.9414`, Precision `0.6290`, Recall `0.9810`, F1 `0.7665`
* `hist_gradient_boosting`: PR-AUC `0.9333`, Precision `0.8716`, Recall `0.8405`, F1 `0.8558`

### 3. Run the Go Inference Service & Scoring Checks

Terminal 1:

```bash
MODEL_PATH=artifacts/model.json ADDR=:8080 go run ./cmd/server

```

Terminal 2:

```bash
make health
make score-entity ENTITY_ID=ENG-042

```

Example output (`ENG-042`, `logreg-v0.3.0`, threshold `0.75`):

```json
{
  "entity_id": "ENG-042[0]",
  "fault_probability": 0,
  "alert": false,
  "threshold": 0.75,
  "model_version": "logreg-v0.3.0"
}

```

```json
{
  "entity_id": "ENG-042[-1]",
  "fault_probability": 0.9951,
  "alert": true,
  "threshold": 0.75,
  "model_version": "logreg-v0.3.0"
}

```

### 4. Make Targets, Tests & Docker

| Target | Purpose | Key Overrides |
| --- | --- | --- |
| `make help` | List targets and descriptions | — |
| `make fetch-data` | Download and extract `CMAPSSData.zip`, stage `FD001` in `data/raw/` | `CMAPSS_URL`, `CMAPSS_WORK_DIR`, `RAW_DIR` |
| `make prepare-data` | Build features CSV with RUL fault labels | `RAW_DATA`, `FEATURES_CSV`, `FAULT_HORIZON` |
| `make export-model` | Train `LogisticRegression`, tune threshold, export `model.json` | `MODEL_JSON`, `WINDOW`, `MIN_PRECISION`, `MIN_RECALL` |
| `make parity-fixture` | Regenerate deterministic parity fixture | `FIXTURE_JSON` |
| `make plots` | Generate diagnostic and parity residual plots | `ENTITY_ID`, `WINDOW`, `PLOTS_DIR`, `FIXTURE_JSON` |
| `make test-python` | Run verbose Python unit tests (`pytest -q -vv -s -l -rA`) | `PYTHON`, `PYTEST` |
| `make test-go` | Run Go unit and parity tests | `GO` |
| `make test-parity` | Run `TestPredictProbabilityMatchesSklearnFixture` | `GO` |
| `make test` | Run Python and Go test suites | — |
| `make score-cycle` | Score one entity row against `POST /predict` (requires running server) | `ENTITY_ID`, `ROW_IDX`, `SERVER_URL` |
| `make score-entity` | Score first (`0`) and final (`-1`) cycles (requires running server) | `ENTITY_ID`, `SERVER_URL` |
| `make docker-build` | Build container image | `IMAGE_NAME` |
| `make docker-run` | Run container serving `artifacts/model.json` | `ADDR`, `IMAGE_NAME` |
| `make health` | Query `GET /health` with `jq` | `SERVER_URL` |

```bash
make help
make fetch-data
make test-python
make test-go
make test
make docker-build
make docker-run

```

