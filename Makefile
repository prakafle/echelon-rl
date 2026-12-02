PY ?= python
SEEDS ?= 0 1 2 3 4

.PHONY: install lint format typecheck test smoke tune train eval summary all slurm clean-smoke

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check src scripts tests
	ruff format --check src scripts tests

format:
	ruff format src scripts tests
	ruff check --fix src scripts tests

typecheck:
	mypy

test:
	$(PY) -m pytest

smoke:            ## whole pipeline on tiny budgets (about 2 minutes on a laptop)
	$(PY) scripts/run_experiment.py smoke

tune:
	for s in $(SEEDS); do for m in myopic base_stock mpc_lp; do \
	  $(PY) scripts/run_experiment.py tune --method $$m --seed $$s; done; done

train:
	for s in $(SEEDS); do for c in configs/ppo_lagrangian.yaml configs/sac_lagrangian.yaml \
	  configs/ablations/ppo_unconstrained.yaml configs/ablations/ppo_fixed_penalty.yaml; do \
	  $(PY) scripts/run_experiment.py train --config $$c --seed $$s; done; done

eval:
	for s in $(SEEDS); do for m in myopic base_stock mpc_lp ppo_lagrangian sac_lagrangian \
	  ppo_unconstrained ppo_fixed_penalty; do $(PY) scripts/run_experiment.py evaluate --method $$m --seed $$s; done; done

summary:
	$(PY) scripts/run_experiment.py summarize

all: tune train eval summary

slurm:            ## submit the full study on a Slurm cluster
	bash scripts/slurm/submit_all.sh

clean-smoke:
	rm -rf results/smoke
