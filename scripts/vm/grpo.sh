#!/usr/bin/env bash
# Stage 2-3 queue on the v6e-8: SFT (if its adapter is missing), eval the SFT adapter on held-out goals, then GRPO.
# Held-out = heldout_family (C) + heldout_seed (every variant of A5, B4, D3; no SFT pair or GRPO goal comes from them).
# GRPO resumes from gs://.../ckpt/$GRPO when rerun (Tunix checkpoint: LoRA, optimizer, step, data position).
G=$HOME/gadget; source $G/env.sh; export HF_HUB_CACHE HF_HUB_OFFLINE=1 JAX_COMPILATION_CACHE_DIR=$G/.jax_cache
cd $G/probe
SFT=${SFT:-sft2}; GRPO=${GRPO:-grpo1}; GOALS=${GOALS:-data/goals_v2.jsonl}; SFTDATA=${SFTDATA:-data/sft_v2.jsonl}
B=gs://$GCS_BUCKET
COMMON=(--model_path google/gemma-4-26B-A4B-it --model_config gemma4_26b_a4b_it --sim_python $G/venv_k/bin/python
  --goals $GOALS --goals_per_step 8 --num_generations 8 --max_turns 2 --max_tokens_per_turn 1024
  --max_prompt_length 1536 --lora_rank 16 --lora_alpha 32 --mesh fsdp=1,tp=8 --v2_device_size_gib 12 --v2_page_size 16
  --v2_max_batched_tokens 4096 --v2_num_scheduler_steps 4 --compute_logps_chunk_size 512 --sim_window_s 1.0)
run() { local name=$1; shift; mkdir -p $G/runs/$name
  $G/venv_tunix/bin/python rl/train_gadget.py --out_dir $G/runs/$name "${COMMON[@]}" "$@" > $G/runs/$name/stdout.log 2>&1
  echo "exit $?" >> $G/runs/$name/stdout.log; gcloud storage rsync -r $G/runs/$name $B/runs/$name >/dev/null 2>&1; }
while pgrep -f sft_gadget.py >/dev/null; do sleep 30; done
[ -f $G/runs/$SFT/lora/adapter.safetensors ] || bash scripts/vm/sft.sh $SFT --data $SFTDATA
[ -f $G/runs/$SFT/lora/adapter.safetensors ] || { echo "no SFT adapter"; exit 1; }
gcloud storage rsync -r $G/runs/$SFT $B/runs/$SFT >/dev/null 2>&1
[ -f $G/runs/eval_${SFT}_heldout/lora/adapter_config.json ] || run eval_${SFT}_heldout --init_lora $G/runs/$SFT/lora --eval_only 1 --split heldout_family,heldout_seed --num_steps 9 --seed 102 --save_every 0
run $GRPO --init_lora $G/runs/$SFT/lora --expert_lora_rank 16 --split train --num_steps ${STEPS:-200} \
  --lr 3e-5 --lr_warmup 5 --profile_steps ${PROFILE:-6,8} --ckpt_dir $B/ckpt/$GRPO --save_every 10 --seed 0 \
  --sim_servers ${SIM_SERVERS:-1} --sim_cpus_per_server ${SIM_CPUS:-0}
