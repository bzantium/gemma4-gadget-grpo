#!/usr/bin/env bash
# CPU end-to-end test: 2 two-turn GRPO steps of a tiny random Gemma 4 MoE (real 26B-A4B-it tokenizer
# and chat template, 8 host CPU devices, tp=8 mesh, vanilla_v2 sharing the LoRA actor's weights)
# through the real sim_server.py. About 3 min and ~2.8 GB RSS for the trainer + ~0.7 GB for the
# simulator. A random model never writes JSON, so --debug_ref_answer_prob sends the goal's reference
# design to the simulator for 40% of answers: rewards vary and the LoRA actually moves.
#   bash rl/test_tiny_e2e.sh [out_dir] [extra flags]
# Expert LoRA + KL variant that fits ~2.9 GB: --mesh fsdp=1,tp=2 --tiny_heads 4 --expert_lora_rank 8 --beta 0.04
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-/tmp/gadget_rl_tiny}; shift || true
PY=${PY:-../.venv-tunix/bin/python}
mkdir -p "$OUT"
if [ -z "${CHECK_ONLY:-}" ]; then  # CHECK_ONLY=1: only check an existing out_dir
rm -f "$OUT"/{steps,episodes,events}.jsonl "$OUT"/prompts.txt
MALLOC_ARENA_MAX=2 $PY rl/train_gadget.py --tiny --out_dir "$OUT" --num_steps 2 --goals_per_step 2 --num_generations 4 \
  --max_tokens_per_turn 32 --mesh fsdp=1,tp=8 --v2_device_size_gib 0.02 --compute_logps_chunk_size 32 \
  --train_trajectory_micro_batch_size 1 --v2_max_batched_tokens 256 --v2_chunked_prefill_length 256 \
  --debug_ref_answer_prob 0.4 "$@" > "$OUT/stdout.log" 2>&1
fi
$PY - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
steps = [json.loads(l) for l in open(f"{out}/steps.jsonl")]
ev = {e["event"]: e for e in map(json.loads, open(f"{out}/events.jsonl"))}
assert len(steps) == 2, steps
assert os.environ.get("ALLOW_SEPARATE") or ev["rl_engine_ready"]["rollout_shares_actor_arrays"] is True, ev["rl_engine_ready"]
assert all(s["episodes"] == 8 for s in steps)
assert any(s["second_turn_rate"] > 0 for s in steps), "no second turns"
assert ev["lora_saved"]["lora_b_norm"] > 0, "LoRA did not move"
for s in steps:
  print({k: s[k] for k in ("step", "wall_s", "rollout_s", "sim_s", "train_s", "reward_mean", "reward_turn1_mean",
                           "success_rate", "second_turn_rate", "mean_tokens_per_turn", "host_rss_gib")})
print("lora_b_norm", ev["lora_saved"]["lora_b_norm"], "OK")
EOF
