export GPU ?= $(shell nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -oiE 'v100|h100' | tr A-Z a-z)
CMD ?= bash
-include .env
STORAGE_DIR ?= .
export APP_UID := $(shell id -u)
export APP_GID := $(shell id -g)
export DOCKER_GID := $(shell stat -c %g /var/run/docker.sock 2>/dev/null)

REMOTE_LOGS ?= dense-to-moe/logs

ifeq ($(firstword $(MAKECMDGOALS)),logs)
SERVER := $(word 2,$(MAKECMDGOALS))
REMOTE_LOGS := $(or $(word 3,$(MAKECMDGOALS)),$(REMOTE_LOGS))
LOGS_ARGS := $(wordlist 2,3,$(MAKECMDGOALS))
ifneq ($(LOGS_ARGS),)
# These are arguments, so make must not build them as targets.
$(eval $(LOGS_ARGS):;@:)
endif
else ifeq ($(GPU),)
$(error No supported GPU detected; set GPU=v100 or GPU=h100)
endif

LABEL := project=dense-to-moe
# Inspect Ai sandboxes
SANDBOX := name=^/?inspect-

.PHONY: build run benchmark calibration tuning logs fix-permissions clean-containers clean

build:
	docker compose build

run: build
	@mkdir -p $(addprefix $(STORAGE_DIR)/,logs data .cache/$(GPU) .cache/huggingface)
	@trap : INT; docker compose run --rm app $(CMD); status=$$?; trap '' INT; \
	$(MAKE) clean-containers; exit $$status

benchmark:
	@$(MAKE) --no-print-directory run CMD="python -m benchmark.main"

calibration:
	@$(MAKE) --no-print-directory run CMD="python -m moe.calibration.main"

tuning:
	@$(MAKE) --no-print-directory run CMD="python -m tuning.main"

# Copies logs from a server, e.g. make logs v100s-03 or make logs v100s-03 other/logs.
# The recipe stays silent so that REMOTE from .env doesn't reach the console.
logs:
	$(if $(and $(SERVER),$(REMOTE)),,$(error Usage: make logs <gpu> [remote path], with REMOTE=user@gpu-<gpu>.<domain> in .env))
	@mkdir -p $(STORAGE_DIR)/logs/$(SERVER)
	@rsync -az --info=progress2 $(subst <gpu>,$(SERVER),$(REMOTE)):$(REMOTE_LOGS)/ $(STORAGE_DIR)/logs/$(SERVER)/

# Takes over files from when the container ran as root. This walks the whole
# share, so run it once per server rather than on every start.
fix-permissions:
	docker compose run --rm --user 0 app chown -R $(APP_UID):$(APP_GID) /app/logs /app/data /home/app/.cache

clean-containers:
	docker ps -aq --filter 'label=$(LABEL)' | xargs -r docker rm -f
	docker ps -aq --filter '$(SANDBOX)' | xargs -r docker rm -f
	docker network ls -q --filter '$(SANDBOX)' | xargs -r docker network rm
	docker volume ls -q --filter '$(SANDBOX)' | xargs -r docker volume rm

clean: clean-containers
	docker images -q --filter 'label=$(LABEL)' | xargs -r docker rmi -f
	docker images -q --filter 'reference=hb__*' --filter 'reference=inspect-*' | xargs -r docker rmi -f
