.PHONY: setup lint format test data train eval generate app web serve-web deploy-space push-data pull-data push-model clean

setup:
	pip install -e ".[dev,app]"
	pre-commit install

lint:
	ruff check src tests scripts app
	black --check src tests scripts app

format:
	ruff check --fix src tests scripts app
	black src tests scripts app

test:
	pytest -q
	node --test web/tests/lib.test.mjs

data:
	python scripts/prepare_data.py --config configs/default.yaml

train:
	python scripts/train.py --config configs/default.yaml

eval:
	python scripts/evaluate.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best.pt

generate:
	python scripts/generate.py --config configs/default.yaml --n 1000 --target Tg=400

app:
	python app/app.py

web:
	python scripts/deploy_space.py --config configs/default.yaml --dry-run

serve-web:
	python -m http.server 8765 --bind 127.0.0.1 -d artifacts/space

deploy-space:
	python scripts/deploy_space.py --config configs/default.yaml

push-data:
	python scripts/hub_data.py push --config configs/default.yaml

pull-data:
	python scripts/hub_data.py pull --config configs/default.yaml

push-model:
	python scripts/push_model.py --config configs/default.yaml --report artifacts/eval/report.json

clean:
	rm -rf .pytest_cache **/__pycache__
