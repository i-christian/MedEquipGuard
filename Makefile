.PHONY: help \
	fetch-data verify-data \
	prepare-data export-model parity-fixture plots \
	test-python test-go test-parity test \
	score-entity score-cycle \
	docker-build docker-run health

PLOTS_DIR ?= artifacts/plots
PYTHON ?= python3
PYTEST ?= pytest
GO ?= go

RAW_DIR ?= data/raw
RAW_DATA ?= data/raw/train_FD001.txt
CMAPSS_WORK_DIR ?= /tmp/cmapss
FEATURES_CSV ?= data/processed/features.csv
MODEL_JSON ?= artifacts/model.json
FIXTURE_JSON ?= cmd/server/testdata/parity_fixture.json

SHA256SUMS_FILE ?=
STRICT_SHA256 ?= 0
FD001_TRAIN_SHA256 ?=
FD001_TEST_SHA256 ?=
FD001_RUL_SHA256 ?=
VERIFY_BEFORE_PREPARE ?= 0

FETCH_ENV = \
	WORK_DIR="$(CMAPSS_WORK_DIR)" \
	RAW_DIR="$(RAW_DIR)" \
	SHA256SUMS_FILE="$(SHA256SUMS_FILE)" \
	STRICT_SHA256="$(STRICT_SHA256)" \
	FD001_TRAIN_SHA256="$(FD001_TRAIN_SHA256)" \
	FD001_TEST_SHA256="$(FD001_TEST_SHA256)" \
	FD001_RUL_SHA256="$(FD001_RUL_SHA256)"

WINDOW ?= 5
FAULT_HORIZON ?= 20
MIN_PRECISION ?= 0.70
MIN_RECALL ?= 0.85

ENTITY_ID ?= ENG-042
ROW_IDX ?= -1
ADDR ?= :8080
SERVER_URL ?= http://localhost:8080
IMAGE_NAME ?= medequip-guard:latest

help:
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

fetch-data: ## Download and extract CMAPSSData.zip into data/raw/
	$(FETCH_ENV) VERIFY_ONLY=0 bash scripts/fetch_cmapss.sh

verify-data: ## Verify FD001 file presence and optional SHA-256 checksums
	$(FETCH_ENV) VERIFY_ONLY=1 bash scripts/fetch_cmapss.sh

prepare-data: ## Prepare FD001 features CSV with RUL fault labels
	@if [ "$(VERIFY_BEFORE_PREPARE)" = "1" ]; then $(MAKE) --no-print-directory verify-data; fi
	PYTHONPATH=. $(PYTHON) -m ml.prepare_data \
		--input "$(RAW_DATA)" \
		--output "$(FEATURES_CSV)" \
		--fault-horizon "$(FAULT_HORIZON)"

export-model: ## Train LogisticRegression, tune threshold on validation split, export model.json
	PYTHONPATH=. $(PYTHON) -m ml.export_model \
		--input "$(FEATURES_CSV)" \
		--output "$(MODEL_JSON)" \
		--window "$(WINDOW)" \
		--min-precision "$(MIN_PRECISION)" \
		--min-recall "$(MIN_RECALL)"

parity-fixture: ## Regenerate deterministic scikit-learn parity fixture for Go tests
	PYTHONPATH=. $(PYTHON) -m ml.generate_parity_fixture --output "$(FIXTURE_JSON)"

plots: ## Generate diagnostic and parity residual plots
	PYTHONPATH=. $(PYTHON) -m ml.visualise \
		--features-csv "$(FEATURES_CSV)" \
		--model-json "$(MODEL_JSON)" \
		--fixture-json "$(FIXTURE_JSON)" \
		--entity-id "$(ENTITY_ID)" \
		--window "$(WINDOW)" \
		--out-dir "$(PLOTS_DIR)"

test-python: ## Run Python unit tests
	PYTHONPATH=. $(PYTEST) -q -vv -s -l -rA

test-go: ## Run Go unit and parity tests
	$(GO) test -v ./...

test-parity: ## Run only the Go sklearn parity test
	$(GO) test -v ./cmd/server -run TestPredictProbabilityMatchesSklearnFixture

test: test-python test-go ## Run Python and Go test suites

score-cycle: ## Score a single entity cycle (ENTITY_ID=ENG-042 ROW_IDX=-1) against /predict
	@PYTHONPATH=. $(PYTHON) -m ml.score_cycle \
		--entity-id "$(ENTITY_ID)" \
		--row-idx "$(ROW_IDX)" \
		--window "$(WINDOW)" \
		--features-csv "$(FEATURES_CSV)" \
		--server-url "$(SERVER_URL)" | jq .

score-entity: ## Compare first (0) vs final (-1) cycle on ENTITY_ID against /predict
	@for idx in 0 -1; do \
		$(MAKE) --no-print-directory score-cycle ENTITY_ID="$(ENTITY_ID)" ROW_IDX="$$idx"; \
	done | jq .

docker-build: ## Build MedEquipGuard Docker image
	docker build -t "$(IMAGE_NAME)" .

docker-run: ## Run MedEquipGuard container on ADDR (default :8080)
	docker run --rm -p "$${ADDR#:}:8080" -e ADDR=":8080" -e MODEL_PATH="/app/artifacts/model.json" "$(IMAGE_NAME)"

health: ## Check /health endpoint
	@curl -sf "$(SERVER_URL)/health" | jq .
