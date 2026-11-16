export GPU ?= $(shell nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -oiE 'v100|a100|h100' | tr A-Z a-z)
-include .env
STORAGE_DIR ?= .
CACHE_DIR ?= ./.cache
export APP_UID := $(shell id -u)
export APP_GID := $(shell id -g)
export DOCKER_GID := $(shell stat -c %g /var/run/docker.sock 2>/dev/null)
CMD ?= bash

ifeq ($(GPU),)
$(error No supported GPU detected; set GPU=v100, GPU=a100 or GPU=h100)
endif

LABEL := project=dense-to-moe
SANDBOX := name=^/?inspect-
TASK_IMAGES := hb__* inspect-* terminal-lego/* alexgshaw/* public.ecr.aws/d3j8x8q7/* jyangballin/swesmith.* ghcr.io/laude-institute/t-bench/*

.PHONY: build run benchmark clean

build:
	docker compose build

run: build
	@mkdir -p $(STORAGE_DIR)/.cache/huggingface $(CACHE_DIR)/$(GPU)
	docker compose run --rm app $(CMD)

benchmark:
	@$(MAKE) --no-print-directory run CMD="python -m benchmark.main"

clean:
	docker ps -aq --filter 'label=$(LABEL)' | xargs -r docker rm -f
	docker ps -aq --filter '$(SANDBOX)' | xargs -r docker rm -f
	docker network ls -q --filter '$(SANDBOX)' | xargs -r docker network rm
	docker volume ls -q --filter '$(SANDBOX)' | xargs -r docker volume rm
	-docker images --format '{{.Repository}}:{{.Tag}}' $(foreach ref,$(TASK_IMAGES),--filter 'reference=$(ref)') | xargs -r docker rmi
	docker images -q --filter 'label=$(LABEL)' | xargs -r docker rmi -f
