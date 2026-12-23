-include .env
export GPU ?= $(shell nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -oiE 'v100|a100|h100' | tr A-Z a-z)
export STORAGE_DIR := $(abspath $(or $(STORAGE_DIR),.))
export CACHE_DIR := $(abspath $(or $(CACHE_DIR),.cache))
export APP_UID := $(shell id -u)
export APP_GID := $(shell id -g)
export DOCKER_GID := $(shell stat -c %g /var/run/docker.sock 2>/dev/null)
export COMMIT := $(shell git rev-parse --short HEAD)
CMD ?= bash

LABEL := project=dense-to-moe
SANDBOX := name=^/?inspect-
TASK_IMAGES := hb__* inspect-* terminal-lego/* alexgshaw/* public.ecr.aws/d3j8x8q7/* jyangballin/swesmith.* ghcr.io/laude-institute/t-bench/*

ifeq ($(firstword $(MAKECMDGOALS)),logs)
# `make logs <gpu> <remote dir>`: the arguments arrive as goals, so make them no-ops.
SERVER := $(word 2,$(MAKECMDGOALS))
REMOTE_DIR := $(word 3,$(MAKECMDGOALS))
$(foreach arg,$(SERVER) $(REMOTE_DIR),$(eval $(arg):;@:))
else ifeq ($(GPU),)
$(error No supported GPU detected; set GPU=v100, GPU=a100 or GPU=h100)
endif

.PHONY: run benchmark moe logs clean

run:
	@mkdir -p $(STORAGE_DIR)/.cache/huggingface $(CACHE_DIR)/$(GPU)
	docker compose run --build --rm app $(CMD) $(ARGS)

benchmark: CMD := python -m benchmark.main
benchmark: run

moe: CMD := python -m moe.main
moe: run

logs:
	$(if $(and $(SERVER),$(filter /%,$(REMOTE_DIR)),$(REMOTE)),,$(error Usage: make logs <gpu> <absolute remote dir>, with REMOTE set in .env))
	rsync -azH --delete --info=progress2 --no-inc-recursive $(subst <gpu>,$(SERVER),$(REMOTE)):$(REMOTE_DIR)/ logs/

clean:
	docker ps -aq --filter 'label=$(LABEL)' | xargs -r docker rm -f
	docker ps -aq --filter '$(SANDBOX)' | xargs -r docker rm -f
	docker network ls -q --filter '$(SANDBOX)' | xargs -r docker network rm
	docker volume ls -q --filter '$(SANDBOX)' | xargs -r docker volume rm
	-docker images --format '{{.Repository}}:{{.Tag}}' $(foreach ref,$(TASK_IMAGES),--filter 'reference=$(ref)') | xargs -r docker rmi
	# Reference filters miss untagged images, so match their compose project or digest instead.
	-docker images -aq --filter dangling=true | sort -u | xargs -r docker image inspect --format '{{.Id}} {{json .}}' | awk '/"com.docker.compose.project":"inspect-|"swerebenchv2\//{print $$1}' | xargs -r docker rmi -f
	docker images -q --filter 'label=$(LABEL)' | xargs -r docker rmi -f
	docker image prune -f --filter 'label=$(LABEL)'
