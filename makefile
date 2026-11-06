export GPU ?= $(shell nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -oiE 'v100|h100' | tr A-Z a-z)
CMD ?= bash
-include .env
STORAGE_DIR ?= .
export APP_UID := $(shell id -u)
export APP_GID := $(shell id -g)
export DOCKER_GID := $(shell stat -c %g /var/run/docker.sock)

ifeq ($(GPU),)
$(error No supported GPU detected; set GPU=v100 or GPU=h100)
endif

LABEL := project=dense-to-moe
# Inspect Ai sandboxes
SANDBOX := name=^/?inspect-

.PHONY: build run benchmark calibration tuning fix-permissions clean-containers clean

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
