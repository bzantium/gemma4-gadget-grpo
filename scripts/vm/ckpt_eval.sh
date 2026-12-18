#!/usr/bin/env bash
# grpo2 adapter exports for steps 40-60 failed (disk full). Rebuild adapters from the Orbax checkpoints
# (export_only), then fast-eval step 60 then 50; then GRPO2_DONE (optax bench follows).
G=$HOME/gadget; B=gs://$GCS_BUCKET; cd $G/probe
source $G/env.sh; export HF_HUB_CACHE HF_HUB_OFFLINE=1 JAX_COMPILATION_CACHE_DIR=$G/.jax_cache
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
COMMON=(--model_path google/gemma-4-26B-A4B-it --model_config gemma4_26b_a4b_it --sim_python $G/venv_k/bin/python
  --num_generations 8 --max_turns 2 --max_tokens_per_turn 1024 --max_prompt_length 1536 --lora_rank 16 --lora_alpha 32
  --mesh fsdp=1,tp=8 --v2_device_size_gib 12 --v2_page_size 16 --v2_max_batched_tokens 4096 --v2_num_scheduler_steps 4
  --compute_logps_chunk_size 512 --sim_window_s 1.0 --sim_servers 8 --sim_cpus_per_server 18 --expert_lora_rank 16)
fasteval() {  # name adapter_dir
  mkdir -p $G/runs/$1
  $G/venv_tunix/bin/python rl/train_gadget.py --out_dir $G/runs/$1 "${COMMON[@]}" --goals data/goals_v2.jsonl \
    --init_lora $2 --eval_only 1 --eval_skip_train 1 --split heldout_family,heldout_seed --goals_per_step 24 \
    --num_steps 3 --seed 102 --save_every 0 > $G/runs/$1/stdout.log 2>&1
  echo "exit $?" >> $G/runs/$1/stdout.log; gcloud storage rsync -r -x ".*lora.*" $G/runs/$1 $B/runs/$1 >/dev/null 2>&1
}
seed_score() {  # 2-turn success % on held-out seed goals A5/B4/D3 of an eval run
  python3 -c "
import json,sys
e=[json.loads(l) for l in open(sys.argv[1])]; s=[x['success'] for x in e if x['goal'][:2] in ('A5','B4','D3')]
print(round(100*sum(s)/len(s),1))" $G/runs/$1/episodes.jsonl
}

export_step() {  # N: adapter of grpo2 checkpoint N -> runs/grpo2_export$N/lora
  gcloud storage rm -r $B/ckpt/grpo2_x$1 >/dev/null 2>&1
  gcloud storage cp -r $B/ckpt/grpo2/actor/$1 $B/ckpt/grpo2_x$1/actor/ >/dev/null 2>&1
  mkdir -p $G/runs/grpo2_export$1
  $G/venv_tunix/bin/python rl/train_gadget.py --out_dir $G/runs/grpo2_export$1 "${COMMON[@]}" --goals data/goals_v3.jsonl \
    --split train --goals_per_step 8 --num_steps 400 --ckpt_dir $B/ckpt/grpo2_x$1 --save_every 10 --export_only 1 \
    > $G/runs/grpo2_export$1/stdout.log 2>&1
  grep -o '"event": "\(resume_point\|lora_saved\)"[^}]*' $G/runs/grpo2_export$1/events.jsonl
}
until grep -q OPTAX_DONE $HOME/optax-check/bench_runner.log 2>/dev/null || ! pgrep -f optax_bench.sh >/dev/null; do sleep 20; done
log "optax bench finished; grpo2 ckpt evals"
for N in 60 50; do
  log "export grpo2 step $N"; export_step $N
  [ -f $G/runs/grpo2_export$N/lora/adapter.safetensors ] || { log "export $N failed"; continue; }
  fasteval eval_grpo2s${N}_heldout $G/runs/grpo2_export$N/lora; log "step $N seed score $(seed_score eval_grpo2s${N}_heldout)"
  rm -rf $G/runs/eval_grpo2s${N}_heldout/lora
  [ $(date -u +%s) -gt $(date -u -d "today 09:05" +%s) ] && { log "past 09:05Z: stop evals"; break; }
done
log GRPO2_EVALS_DONE
