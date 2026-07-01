.PHONY: setup lint format test data train eval generate app clean

setup:
	pip install -e ".[dev,app]"
	pre-commit install

lint:
	ruff check src tests scripts
	black --check src tests scripts

format:
	ruff check --fix src tests scripts
	black src tests scripts

test:
	pytest -q

data:
	python scripts/prepare_data.py --config configs/default.yaml

train:
	python scripts/train.py --config configs/default.yaml

eval:
	python scripts/evaluate.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best.pt

generate:
	python scripts/generate.py --checkpoint artifacts/checkpoints/best.pt --n 1000 --tg 400

app:
	python app/app.py

clean:
	rm -rf .pytest_cache **/__pycache__
