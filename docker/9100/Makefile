SHELL := /bin/bash
.DEFAULT_GOAL := help
BASE := r2s-sim:a57a09ebf0-9100-v2
BASE_ID := sha256:052be286065a0c0c0d675d94479394bf79440febc711b07a275ca86fcba2a33d
export CHECK_UID := $(shell id -u)
export CHECK_GID := $(shell id -g)
export CHECK_REV := $(shell git rev-parse --short=12 HEAD)
COMPOSE := docker compose --env-file /dev/null -f compose.yaml -p dev-curobo-v2
.PHONY: help doctor build test
help:
	@echo 'make doctor | make build | make test (offline source checks only)'
doctor:
	@test "$(CHECK_UID)" != 0 && test -n "$(CHECK_REV)"
	@test "$$(docker image inspect --format '{{.Id}}' $(BASE))" = "$(BASE_ID)" || { echo 'Missing or changed local check base. See README.'; exit 1; }
	@$(COMPOSE) config -q
	@echo "Source $(CHECK_REV), uid:gid $(CHECK_UID):$(CHECK_GID), base $(BASE_ID)"
build: doctor
	@test "$$(df -B1 --output=avail . | tail -1)" -gt 86973087744 || { echo 'Need more than 81 GiB available'; exit 1; }
	@$(COMPOSE) build --pull=false check
test: doctor
	@set -euo pipefail; umask 077; out="$$HOME/.local/state/9100-checks/dev-curobo-v2"; mkdir -p "$$out"; \
	log=$$(mktemp "$$out/$(CHECK_REV).XXXXXXXX"); echo "Log $$log"; \
	$(COMPOSE) run --rm --no-deps --pull never -T check 2>&1 | tee "$$log"
