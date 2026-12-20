.PHONY: test lint format format-check check run

test:
	python -m pytest -v

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

check:
	ruff check .
	ruff format --check .
	python -m pytest -v

run:
	python -m uvicorn API.main:app --reload