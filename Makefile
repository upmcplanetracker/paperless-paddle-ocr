.PHONY: help install lock lint format typecheck test check build build-openvino run compose-up compose-down clean

IMAGE ?= paperless-paddle-ocr:dev

help:
	@echo "Targets: install lock lint format typecheck test check build build-openvino run compose-up compose-down clean"

install:
	pip install -r requirements-dev.txt

# Re-resolve requirements.in into the hashed requirements.txt lockfile.
# Run this under Python 3.13 on linux x86_64 so the lock matches the image.
# requirements-openvino.txt is re-resolved against the fresh base lock so
# both images share the same versions of every common package.
lock:
	pip-compile --upgrade --generate-hashes --allow-unsafe --strip-extras -o requirements.txt requirements.in
	cp requirements.txt requirements-openvino.txt
	pip-compile --generate-hashes --allow-unsafe --strip-extras -o requirements-openvino.txt requirements-openvino.in

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .

typecheck:
	mypy ocr_worker.py vision_llm.py worker

test:
	pytest -v

check: lint typecheck test

build:
	docker build -t $(IMAGE) .

build-openvino:
	docker build --build-arg VARIANT=openvino -t $(IMAGE)-openvino .

run: build
	docker run --rm --env-file .env -p 8081:8080 $(IMAGE)

compose-up:
	docker compose up -d --build

compose-down:
	docker compose down

clean:
	find . -name '__pycache__' -exec rm -rf {} +
	rm -rf .mypy_cache .ruff_cache .pytest_cache
