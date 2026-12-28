.PHONY: test lint typecheck demo all

test:
	uv run pytest -q --cov=capsule_memory --cov-fail-under=80

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy --strict src

demo:
	uv run python -m capsule_memory.cli.demo

all: lint typecheck test
