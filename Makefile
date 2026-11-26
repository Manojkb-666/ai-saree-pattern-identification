.PHONY: help install inspect test lint format train eval run-api run-frontend clean

help:
	@echo "DeepLure AIE-CASE: Color-Invariant Saree Recognition"
	@echo "----------------------------------------------------"
	@echo "make install       Install python requirements"
	@echo "make inspect       Run dataset inspection audit"
	@echo "make test          Run pytest suite"
	@echo "make train         Train model using default config"
	@echo "make eval          Evaluate model checkpoint"
	@echo "make run-api       Start FastAPI inference service"
	@echo "make run-frontend  Start Streamlit demo interface"

install:
	pip install -r requirements.txt

inspect:
	python3 scripts/inspect_dataset.py data/deeplure_raw/sarees_dataset data/inspection_report.json

test:
	pytest -v tests/

train:
	python3 -m training.trainer --config config/default.yaml

eval:
	python3 -m evaluation.evaluator --config config/default.yaml

run-api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-frontend:
	streamlit run frontend/app.py --server.port 8501

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
