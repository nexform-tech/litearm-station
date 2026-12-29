# LiteArm Station - Makefile
#
# Prerequisites: Python 3.10+ and git.
#
# Common targets:
#   make sdk           Fetch and install the pinned SDK submodules (sdk/) into the Python env
#   make install       Install the core package with test + GUI extras (editable)
#   make drivers       Install all driver packages from packages/ (editable)
#   make test          Run the test suite
#   make gates         Run the delivery gates

SHELL := /bin/bash
ROOT := $(CURDIR)

#: Interpreter used by the targets; override for a venv elsewhere
#: (`make sdk PY=.venv/bin/python`).
PY ?= python3

.PHONY: help sdk install drivers test gates

help: ## Show available commands
	@echo 'LiteArm Station'
	@echo
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-10s %s\n", $$1, $$2}'

sdk: ## Install the pinned SDK submodules (litearm-python + litegrip-python) into the Python env
	# 这两个 SDK 不在 PyPI 上: 唯一来源是本仓的 git submodule (sdk/), 版本 = 钉住的 commit。
	# `make sdk` is the single path for dev venv / CI / deployment.
	git submodule update --init --recursive
	$(PY) -m pip install ./sdk/litearm-python ./sdk/litegrip-python

install: ## Install the core package with test + GUI extras (editable)
	$(PY) -m pip install -e ".[test,gui]"

drivers: ## Install the driver packages from packages/ (editable)
	$(PY) -m pip install -e packages/litearm-driver-litearm \
		-e packages/litearm-driver-litearm-mujoco \
		-e packages/litearm-driver-so101

test: ## Run the test suite
	$(PY) -m pytest -q

gates: ## Run the delivery gates
	bash scripts/check_delivery_gates.sh
