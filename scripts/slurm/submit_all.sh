#!/bin/bash
# Submit the full study with dependencies: tune + train (in parallel) -> evaluate -> summarize.
# Run from the repository root:  bash scripts/slurm/submit_all.sh
# Seeds: SEEDS=0-9 bash scripts/slurm/submit_all.sh
set -eu
SEEDS=${SEEDS:-0-4}
mkdir -p results/logs
A="--array=$SEEDS --parsable"

tune=$(sbatch $A scripts/slurm/tune_baselines.sb)
echo "tune baselines: $tune"
declare -A train
for cfg in configs/ppo_lagrangian.yaml configs/sac_lagrangian.yaml \
           configs/ablations/ppo_unconstrained.yaml configs/ablations/ppo_fixed_penalty.yaml; do
    name=$(basename "$cfg" .yaml)
    # SAC does one gradient step per 4 transitions on CPU; give it more time.
    t="02:00:00"; [ "$name" = sac_lagrangian ] && t="04:00:00"
    train[$name]=$(sbatch $A --time=$t --export=ALL,CONFIG=$cfg scripts/slurm/train_array.sb)
    echo "train $name: ${train[$name]}"
done

evals=()
for m in myopic base_stock mpc_lp; do
    evals+=($(sbatch $A --dependency=afterok:$tune --export=ALL,METHOD=$m scripts/slurm/eval_array.sb))
done
for m in "${!train[@]}"; do
    evals+=($(sbatch $A --dependency=afterok:${train[$m]} --export=ALL,METHOD=$m scripts/slurm/eval_array.sb))
done
echo "evaluations: ${evals[*]}"
dep=$(IFS=:; echo "${evals[*]}")
summary=$(sbatch --parsable --dependency=afterok:$dep scripts/slurm/summarize.sb)
echo "summary: $summary"
