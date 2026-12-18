#!/usr/bin/env bash
# Owner plan (c), after vm26b_stop100.sh: goals_v3 from the probe, validate the fast eval on grpo1 step 100,
# start grpo2 from grpo1's step-100 checkpoint (harder goals + dynamic sampling), stop it at DEADLINE on a
# committed checkpoint, then fast-eval grpo2 checkpoints on held-out (seeds select; C logged only).
G=$HOME/gadget; B=gs://$GCS_BUCKET
DEADLINE=${DEADLINE:-08:30}   # UTC; stop grpo2 at the first committed checkpoint after this
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
source $G/env.sh; export HF_HUB_CACHE HF_HUB_OFFLINE=1 JAX_COMPILATION_CACHE_DIR=$G/.jax_cache
cd $G/probe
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
if [ -z "${SKIP_PREP:-}" ]; then
until grep -q STOP100_DONE $G/stop100.log 2>/dev/null; do sleep 20; done
python3 builders/build_goals_v3.py --probe $G/runs/probe_hard/episodes.jsonl --grpo1 $G/runs/grpo1/episodes.jsonl > $G/goals_v3.log 2>&1
cat $G/goals_v3.log; gcloud storage cp data/goals_v3.jsonl data/goals_v3_stats.json $B/runs/goals_v3/ >/dev/null 2>&1
log "fast eval of grpo1 step 100 (validation against the old path)"
t=$(date +%s); fasteval eval_grpo1s100_fast $G/runs/grpo1/lora_step100; log "fast eval took $(( $(date +%s) - t )) s"
fi
# grpo1's step-50 checkpoint was removed by its LatestN(3) policy (80/90/100 remain), so grpo2 starts from
# the step-50 LoRA export (actor + expert LoRA) with a fresh optimizer (Adam moments reset, 5-step warmup).
SRC=0; INIT=${INIT_LORA:-$G/runs/grpo1/lora_step50}
log "grpo2 from adapter $INIT (fresh optimizer)"
mkdir -p $G/runs/grpo2
MID_AT=$((SRC + ${MID_STEPS:-30})); SEED_BAR=${SEED_BAR:-68}   # owner: stop early only if clearly worse than step 50 (74.1, about 2 SE below)
grpo2() {  # extra args; runs (or resumes) grpo2 in the background, sets PID
  $G/venv_tunix/bin/python rl/train_gadget.py --out_dir $G/runs/grpo2 "${COMMON[@]}" --goals data/goals_v3.jsonl \
    --init_lora $INIT --split train --goals_per_step 8 --num_steps 400 --lr 3e-5 --lr_warmup 5 \
    --ckpt_dir $B/ckpt/grpo2 --save_every 10 --keep_ckpts 30 --seed 1 --dynamic_sampling 1 --ds_cooldown ${DS_COOLDOWN:-4} --ds_max_skips 32 \
    "$@" >> $G/runs/grpo2/stdout.log 2>&1 &
  PID=$!
}
latest() { gcloud storage ls $B/ckpt/grpo2/actor/ | grep -o '[0-9]*/$' | tr -d / | sort -n | tail -1; }
stop_at() {  # wait for a committed checkpoint >= $1 (with its adapter export), then stop grpo2; echoes the step
  while kill -0 $PID 2>/dev/null; do
    n=$(latest)
    if [ "${n:-0}" -ge "$1" ] && gcloud storage ls $B/ckpt/grpo2/actor/$n/commit_success.txt >/dev/null 2>&1 \
       && [ -f $G/runs/grpo2/lora_step$n/adapter.safetensors ]; then break; fi
    sleep 15
  done
  kill -TERM $PID 2>/dev/null; sleep 30; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
  echo "${n:-$(latest)}"
}
seed_score() {  # 2-turn success % on held-out seed goals A5/B4/D3 of an eval run
  python3 -c "
import json,sys
e=[json.loads(l) for l in open(sys.argv[1])]; s=[x['success'] for x in e if x['goal'][:2] in ('A5','B4','D3')]
print(round(100*sum(s)/len(s),1))" $G/runs/$1/episodes.jsonl
}
log "grpo2 phase 1: until step $MID_AT"
grpo2; M=$(stop_at $MID_AT); log "grpo2 stopped at $M for the mid eval"
fasteval eval_grpo2s${M}_heldout $G/runs/grpo2/lora_step$M
SC=$(seed_score eval_grpo2s${M}_heldout); log "mid seed score $SC (bar $SEED_BAR)"
gcloud storage rsync -r -x ".*(lora_step|profile).*" $G/runs/grpo2 $B/runs/grpo2 >/dev/null 2>&1
if python3 -c "import sys; sys.exit(0 if float('$SC') >= $SEED_BAR else 1)"; then
  log "grpo2 phase 2: resume until $DEADLINE"
  grpo2
  dl=$(date -u -d "today $DEADLINE" +%s)
  while kill -0 $PID 2>/dev/null && [ $(date +%s) -lt $dl ]; do sleep 30; done
  if kill -0 $PID 2>/dev/null; then L=$(stop_at $(( $(latest) + 1 ))); else L=$(latest); fi
  log "grpo2 stopped at $L"; echo "exit stopped" >> $G/runs/grpo2/stdout.log
  gcloud storage rsync -r -x ".*(lora_step|profile).*" $G/runs/grpo2 $B/runs/grpo2 >/dev/null 2>&1
  [ "$L" != "$M" ] && fasteval eval_grpo2s${L}_heldout $G/runs/grpo2/lora_step$L && log "final seed score $(seed_score eval_grpo2s${L}_heldout)"
else
  log "mid seed score below the bar: grpo2 stopped early, step 50 stays the pick"
fi
log GRPO2_DONE
