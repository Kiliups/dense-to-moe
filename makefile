export GPU ?= $(shell nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -oiE 'v100|a100|h100' | tr A-Z a-z)
CMD ?= bash
-include .env
STORAGE_DIR ?= .
export APP_UID := $(shell id -u)
export APP_GID := $(shell id -g)
export DOCKER_GID := $(shell stat -c %g /var/run/docker.sock 2>/dev/null)

ifneq ($(filter $(firstword $(MAKECMDGOALS)),logs ssh-logs),)
SERVER := $(word 2,$(MAKECMDGOALS))
REMOTE_LOGS := $(word 3,$(MAKECMDGOALS))
LOGS_ARGS := $(wordlist 2,3,$(MAKECMDGOALS))
ifneq ($(LOGS_ARGS),)
# These are arguments, so make must not build them as targets.
$(eval $(LOGS_ARGS):;@:)
endif
else ifeq ($(GPU),)
$(error No supported GPU detected; set GPU=v100, GPU=a100 or GPU=h100)
endif

LABEL := project=dense-to-moe
# Inspect Ai sandboxes
SANDBOX := name=^/?inspect-
# Images the task sandboxes build or pull, but not their base images such as python or ubuntu
TASK_IMAGES := hb__* inspect-* terminal-lego/* alexgshaw/* public.ecr.aws/d3j8x8q7/* jyangballin/swesmith.* ghcr.io/laude-institute/t-bench/*

.PHONY: build run benchmark calibration tuning logs ssh-logs fix-permissions clean-containers clean

build:
	docker compose build

run: build
	@mkdir -p $(addprefix $(STORAGE_DIR)/,logs data .cache/huggingface) $(GPU_CACHE_DIR)
	@trap : INT; docker compose run --rm app $(CMD); status=$$?; trap '' INT; \
	$(MAKE) clean-containers; exit $$status

benchmark:
	@$(MAKE) --no-print-directory run CMD="python -m benchmark.main"

calibration:
	@$(MAKE) --no-print-directory run CMD="python -m moe.calibration.main"

tuning:
	@$(MAKE) --no-print-directory run CMD="python -m tuning.main"

# Replaces ./logs with the logs of a server, e.g. make logs v100s-03 /share/dense-to-moe/logs.
# The recipe stays silent so that REMOTE from .env doesn't reach the console.
# ssh-logs does the same for a machine that reaches the server only through RELAY in .env.
ssh-logs: RSYNC_SSH = -e 'ssh $(or $(RELAY),$(error Set RELAY in .env)) ssh'
logs ssh-logs:
	$(if $(and $(SERVER),$(filter /%,$(REMOTE_LOGS)),$(REMOTE)),,$(error Usage: make $@ <gpu> <absolute remote path>, with REMOTE=user@gpu-<gpu>.<domain> in .env))
	@rsync -az --delete --info=progress2 --no-inc-recursive $(RSYNC_SSH) $(subst <gpu>,$(SERVER),$(REMOTE)):$(REMOTE_LOGS)/ logs/

# Takes over files from when the container ran as root. This walks the whole
# share, so run it once per server rather than on every start.
fix-permissions:
	docker compose run --rm --user 0 app chown -R $(APP_UID):$(APP_GID) /app/logs /app/data /home/app/.cache

clean-containers:
	docker ps -aq --filter 'label=$(LABEL)' | xargs -r docker rm -f
	docker ps -aq --filter '$(SANDBOX)' | xargs -r docker rm -f
	docker network ls -q --filter '$(SANDBOX)' | xargs -r docker network rm
	docker volume ls -q --filter '$(SANDBOX)' | xargs -r docker volume rm
	-docker images --format '{{.Repository}}:{{.Tag}}' $(foreach ref,$(TASK_IMAGES),--filter 'reference=$(ref)') | xargs -r docker rmi

clean: clean-containers
	docker images -q --filter 'label=$(LABEL)' | xargs -r docker rmi -f
