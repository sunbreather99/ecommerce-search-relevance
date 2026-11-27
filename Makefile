.PHONY: help data eda train-baseline train-improved eval test serve docker-build docker-run lint

help:
	@echo "Available commands:"
	@echo "  make data            : Download and sample ESCI dataset"
	@echo "  make eda             : Run exploratory data analysis"
	@echo "  make train-baseline  : Train TF-IDF + GBDT baseline models"
	@echo "  make train-improved  : Fine-tune MiniLM cross-encoder"
	@echo "  make eval            : Evaluate models & save metrics to results/metrics.json"
	@echo "  make test            : Run unit tests with pytest"
	@echo "  make serve           : Start FastAPI ranking service"
	@echo "  make docker-build    : Build Docker container"
	@echo "  make docker-run      : Run Docker container on port 8000"

data:
	python scripts/download_data.py --sample-size 60000 --seed 42

eda:
	python scripts/run_eda.py

train-baseline:
	python scripts/train_baseline.py

train-improved:
	python scripts/train_cross_encoder.py

eval:
	python scripts/evaluate.py

test:
	pytest tests/ -v

serve:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t ecommerce-search-relevance:latest .

docker-run:
	docker run -p 8000:8000 ecommerce-search-relevance:latest

lint:
	python -m pytest tests/ --import-mode=importlib
