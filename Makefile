# First run: make env && make export-model && make up  ->  http://localhost:8080

SHELL := /bin/bash
-include .env
export
WEB_PORT ?= 8080
MODEL_SERVER ?= triton
CHECKPOINT ?= checkpoints/resnet50_cam2_lambda0.5.pth
COMPOSE ?= docker compose
export HOST_UID ?= $(shell id -u)
export HOST_GID ?= $(shell id -g)
GPU := -f docker-compose.yml -f docker-compose.gpu.yml
TRAIN := $(COMPOSE) --profile training

.DEFAULT_GOAL := help
.PHONY: help env bootstrap up up-gpu down restart logs ps build export-model register-model verify-checkpoint train smoke \
        test test-model test-backend test-frontend e2e check schema install dev clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  \033[1m%-17s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------------ run the stack
env: ## Create .env with random secrets (keeps an existing one)
	@test -f .env && echo ".env exists; leaving it" || { \
	  cp .env.example .env; \
	  sed -i.bak "s|^DJANGO_SECRET_KEY=.*|DJANGO_SECRET_KEY=$$(python3 -c 'import secrets;print(secrets.token_urlsafe(50))')|" .env; \
	  sed -i.bak "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')|" .env; \
	  sed -i.bak "s|^DJANGO_SUPERUSER_PASSWORD=.*|DJANGO_SUPERUSER_PASSWORD=$$(python3 -c 'import secrets;print(secrets.token_urlsafe(12))')|" .env; \
	  rm -f .env.bak; echo "Created .env; the admin password is in it (DJANGO_SUPERUSER_PASSWORD)"; }

bootstrap: env export-model up ## First-time setup: create secrets, export the model, and start the stack

up: ## Build and start web, backend, database and model service; wait until healthy
	@test -f .env || { echo "No .env yet: run 'make env' first."; exit 1; }
	@ls model_repository/resnet_cam2/[0-9]*/model.pt >/dev/null 2>&1 || { \
	  echo "No exported model in model_repository/. Run 'make export-model' first (one-off, uses the training image)."; exit 1; }
	MODEL_SERVER=$(MODEL_SERVER) $(COMPOSE) up -d --build --wait db model backend web
	@echo ""
	@echo "  Mammogram AI:   http://localhost:$(WEB_PORT)"
	@echo "  API docs:       http://localhost:$(WEB_PORT)/api/docs/"
	@echo "  Admin:          http://localhost:$(WEB_PORT)/admin/  (user $${DJANGO_SUPERUSER_USERNAME:-admin}, password in .env)"
	@echo "  Model server:   $(MODEL_SERVER)   (if Triton cannot run here: make up MODEL_SERVER=python)"
	@echo ""

up-gpu: ## Same as up, with an NVIDIA GPU for the model service
	MODEL_SERVER=$(MODEL_SERVER) $(COMPOSE) $(GPU) up -d --build --wait db model backend web

down: ## Stop the stack (data volumes are kept)
	$(COMPOSE) --profile training down

restart: down up ## Restart the stack

logs: ## Follow logs
	$(COMPOSE) logs -f --tail=100

ps: ## Show container status
	$(COMPOSE) ps

build: ## Build all images, including the training image
	MODEL_SERVER=$(MODEL_SERVER) $(TRAIN) build

# ------------------------------------------------------------------ models
verify-checkpoint: ## Check the checkpoint's SHA-256
	cd checkpoints && sha256sum -c $(notdir $(CHECKPOINT)).sha256

export-model: verify-checkpoint ## Export the checkpoint as a new served version (TorchScript + model card)
	@mkdir -p model_repository outputs
	$(TRAIN) run --rm --no-deps trainer python model/serving/export_checkpoint.py \
	  --checkpoint $(CHECKPOINT) --repository /models --roi-lambda 0.5 --threshold 0.29 \
	  --metrics-from results/06_ROI_Attention
	@$(COMPOSE) ps --status running backend -q | grep -q . && $(MAKE) register-model || \
	  echo "The backend registers new versions when it starts (make up)."

register-model: ## Register new versions with Django (VERSION=n ACTIVATE=1 to promote one)
	$(COMPOSE) exec backend python manage.py register_model \
	  $(if $(VERSION),--model-version $(VERSION),--all-new --activate-if-none) $(if $(ACTIVATE),--activate,)

# ------------------------------------------------------------------ data and training
train: ## Start JupyterLab (http://localhost:8888) and MLflow (http://localhost:5000); set DATA_ROOT in .env
	$(TRAIN) up -d --build trainer mlflow
	@echo "Open training/notebooks/mammo_end_to_end.ipynb. Jupyter token: $(COMPOSE) logs trainer | grep token"

smoke: ## Run the whole notebook on synthetic data in the training image
	$(TRAIN) run --rm --no-deps -e MLFLOW_TRACKING_URI= trainer papermill training/notebooks/mammo_end_to_end.ipynb \
	  /workspace/outputs/smoke.ipynb -p SMOKE True -p MODEL_REPOSITORY /workspace/outputs/smoke_repository --cwd training/notebooks

# ------------------------------------------------------------------ quality
install: ## Local development install (Python and Node)
	python -m pip install -r requirements-dev.txt
	cd frontend && npm ci

test: test-model test-backend test-frontend check ## All tests except the browser end-to-end run

test-model: ## mammo_model, serving and the notebook smoke run
	python -m pytest -q model/tests training/tests

test-backend: ## Django API tests (includes the real model-service integration test when PyTorch is installed)
	cd backend && python -m pytest -q

test-frontend: ## Type-check and build; verify generated API types without requiring a Git checkout
	cd frontend && tmp=$$(mktemp) && trap 'rm -f "$$tmp"' EXIT; \
	  npx openapi-typescript openapi.yaml -o "$$tmp" || exit $$?; \
	  if ! cmp -s "$$tmp" src/shared/api/schema.d.ts; then \
	    echo 'Generated API types are stale; run: npm run gen:api'; \
	    diff -u src/shared/api/schema.d.ts "$$tmp" || true; exit 1; \
	  fi; \
	  npm run build

e2e: ## Playwright upload-to-result against the running stack (make up first)
	BASE_URL=http://localhost:$(WEB_PORT) E2E_USER=$${DJANGO_SUPERUSER_USERNAME:-admin} \
	  E2E_PASSWORD=$${DJANGO_SUPERUSER_PASSWORD} python -m pytest -q e2e

check: ## Duplicate-definition check (each helper defined once; notebooks import, never define)
	python tools/check_duplicates.py

schema: ## Regenerate the OpenAPI schema and the frontend's TypeScript types
	cd backend && DJANGO_TESTING=1 python manage.py spectacular --validate --fail-on-warn --file ../frontend/openapi.yaml
	cd frontend && npm run gen:api

dev: ## Local development without Docker: dev model server :8001, Django :8000, Vite :5173
	@test -n "$$(ls model_repository/resnet_cam2/[0-9]*/model.pt 2>/dev/null)" || \
	  python model/serving/export_checkpoint.py --checkpoint $(CHECKPOINT) --repository model_repository \
	    --roi-lambda 0.5 --threshold 0.29 --metrics-from results/06_ROI_Attention
	@trap 'kill 0' INT TERM; \
	  python model/serving/python_server/server.py --repository model_repository --port 8001 & \
	  (cd backend && DJANGO_DEBUG=1 MODEL_SERVICE_URL=localhost:8001 MODEL_REPOSITORY=../model_repository \
	    sh -c 'python manage.py migrate -v0 && python manage.py createcachetable && python manage.py load_results && \
	           python manage.py register_model --all-new --activate-if-none && python manage.py runserver 8000') & \
	  (cd frontend && npm run dev) & wait

clean: ## Remove containers, volumes (database, media, MLflow) and build output
	$(COMPOSE) --profile training down --volumes --remove-orphans --rmi local
	rm -rf frontend/dist outputs .pytest_cache
