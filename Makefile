SHELL := /bin/bash
PY := .venv/bin/python

.PHONY: setup infra fixtures migrate init worker api test drills stop

setup:                ## create the venv and install SiliconOps
	python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"

infra:                ## start PostgreSQL and the Temporal dev server
	docker compose -f deploy/compose.yaml up -d

fixtures:             ## runner image, fixture repository, model weights
	docker build -q -t siliconops/runner:dev deploy/runner
	$(PY) fixtures/build_repos.py
	mkdir -p var/cache/weights
	test -f var/cache/weights/resnet18-f37072fd.pth || $(PY) -c "from torchvision.models import ResNet18_Weights as W; import shutil, torch, pathlib; W.IMAGENET1K_V1.get_state_dict(progress=True); shutil.copy(pathlib.Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth', 'var/cache/weights/')"

migrate:              ## apply database migrations
	.venv/bin/alembic upgrade head

init: migrate         ## secrets in .env and the global budget account
	.venv/bin/siliconops admin init

worker:               ## Temporal worker (foreground)
	set -a; . ./.env; set +a; $(PY) -m siliconops.worker

api:                  ## HTTP API on 127.0.0.1:8080 (foreground)
	set -a; . ./.env; set +a; .venv/bin/uvicorn siliconops.api.app:app --host 127.0.0.1 --port 8080

test:                 ## unit and integration tests (needs `make infra`)
	$(PY) -m pytest

drills:               ## 10 worker-restart drills (scripted provider, no model spend; needs api running)
	set -a; . ./.env; set +a; $(PY) evals/restart_drill.py --runs 10

stop:
	docker compose -f deploy/compose.yaml stop
