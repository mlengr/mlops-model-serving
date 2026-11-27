export MLFLOW_TRACKING_URI ?= sqlite:///mlflow.db
export MLFLOW_DISABLE_AGENT_HINT = 1

.PHONY: install train serve ui test lint up down

install:
	pip install -e ".[dev]"

train:
	python -m churn.train --rows 20000

serve:
	uvicorn churn.serve:app --reload --port 8000

ui:
	mlflow ui --backend-store-uri $(MLFLOW_TRACKING_URI) --port 5000

test:
	pytest -q

lint:
	ruff check src tests

up:
	docker compose up --build

down:
	docker compose down -v
