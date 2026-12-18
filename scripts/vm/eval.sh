#!/usr/bin/env bash
# Held-out evals behind results/heldout.tsv, with the arguments logged in each run's events.jsonl
# (9 steps x 8 goals x 8 samples = 576 episodes, seed 102, temperature 1, two turns, no thinking).
# Usage on the VM, after setup.sh and grpo.sh:  bash scripts/vm/eval.sh <run name> [<adapter dir>]
#   bash scripts/vm/eval.sh eval_base_heldout                              # base model
#   bash scripts/vm/eval.sh eval_grpo1s50_heldout  ~/gadget/runs/grpo1/lora_step50
#   bash scripts/vm/eval.sh eval_grpo1s100_heldout ~/gadget/runs/grpo1/lora_step100
# GRPO-2 checkpoints were evaluated the same way through scripts/vm/ckpt_eval.sh (8 simulators, 3 steps
# of 72 goals); see docs/known_issues.md for that script's one-off waits.
set -euo pipefail
G=$HOME/gadget; NAME=$1; LORA=${2:-}
source $G/env.sh; export HF_HUB_CACHE HF_HUB_OFFLINE=1 JAX_COMPILATION_CACHE_DIR=$G/.jax_cache
cd $G/probe; mkdir -p $G/runs/$NAME
$G/venv_tunix/bin/python rl/train_gadget.py --out_dir $G/runs/$NAME \
  --model_path google/gemma-4-26B-A4B-it --model_config gemma4_26b_a4b_it --sim_python $G/venv_k/bin/python \
  --goals data/goals_v2.jsonl --split heldout_family,heldout_seed --num_steps 9 --goals_per_step 8 \
  --num_generations 8 --max_turns 2 --max_tokens_per_turn 1024 --max_prompt_length 1536 --thinking 0 \
  --temperature 1.0 --lora_rank 16 --lora_alpha 32 \
  --mesh fsdp=1,tp=8 --v2_device_size_gib 12 --v2_page_size 16 --v2_max_batched_tokens 4096 \
  --v2_num_scheduler_steps 4 --eval_only 1 --seed 102 --save_every 0 ${LORA:+--init_lora $LORA --expert_lora_rank 16} \
  > $G/runs/$NAME/stdout.log 2>&1
