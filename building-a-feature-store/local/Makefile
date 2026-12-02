# Feature store local template. Each target maps to a framework phase (docs/10).
PY      ?= .venv/bin/python
FEAST   ?= .venv/bin/feast
export MLFLOW_TRACKING_URI ?= http://localhost:5000
export MLFLOW_DISABLE_AGENT_HINT = 1
NOW     := $(shell date -u +%Y-%m-%dT%H:%M:%S)
START   := $(shell date -u -d "400 days ago" +%Y-%m-%dT%H:%M:%S 2>/dev/null || date -u -v-400d +%Y-%m-%dT%H:%M:%S)

.PHONY: help venv up down data features apply train materialize materialize-full serve serve-docker stream attack simulate monitor flow ui test all clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

venv:            ## create .venv with uv (Python 3.11) and install deps
	uv venv --python 3.11 .venv && uv pip install --python $(PY) -r requirements.txt

up:              ## start redis, mlflow, prefect (docker compose)
	docker compose up -d --build redis mlflow prefect

down:            ## stop containers
	docker compose --profile serving down

data:            ## P2: generate synthetic raw data
	$(PY) scripts/generate_data.py

features:        ## P5: compute offline feature tables (DuckDB)
	$(PY) pipelines/build_features.py

apply:           ## P6/P9: register definitions in the Feast registry
	cd feature_repo && ../$(FEAST) apply

train:           ## P6: PIT training set -> model -> MLflow registry
	$(PY) training/train.py

materialize:     ## P7: incremental offline -> online (since last run recorded in the registry)
	cd feature_repo && ../$(FEAST) materialize-incremental $(NOW)

materialize-full: ## P7: full reload (first load, or after the online store was wiped)
	cd feature_repo && ../$(FEAST) materialize $(START) $(NOW)

serve:           ## P8: run the API on the host (port 8000)
	.venv/bin/uvicorn serving.app:app --port 8000

serve-docker:    ## P8: run the API in docker compose
	docker compose --profile serving up -d --build api

stream:          ## P5/P8: push streaming events and score them
	$(PY) streaming/push_events.py --events 20 --score http://localhost:8000

attack:          ## simulate a card-testing burst on customer 42
	$(PY) streaming/push_events.py --events 6 --attack 42 --score http://localhost:8000

simulate:        ## live terminal view of the streaming path (warm-up, attack, cool-down)
	$(PY) streaming/simulate.py --api http://localhost:8000

monitor:         ## P10: freshness + drift report (reports/drift_report.html)
	$(PY) monitoring/drift_report.py

flow:            ## P11: run the Prefect daily pipeline once
	$(PY) orchestration/flows.py

ui:              ## P9: Feast web UI (registry browser) on http://localhost:8888
	cd feature_repo && ../$(FEAST) ui --port 8888

test:            ## run the test suite
	$(PY) -m pytest -q tests

all: data features apply train materialize-full   ## full offline + online setup

clean:           ## delete generated data, models, reports
	rm -rf data reports mlflow.db mlruns mlartifacts
