# Provenance

Copied from the working folder (probe) at its commit `2f751aa` by `scripts/import_probe.py`;
private strings scrubbed (home paths, bucket, project, VM names). The v6e-8 runs were mirrored
from the VM to the GCS bucket and from there to the probe; adapters, checkpoints and
TensorBoard logs stay in the bucket. sha256 prefixes are of the copies in this repo.

| file in this repo | source in the probe | sha256 |
|---|---|---|
| gadget/__init__.py | gadget/__init__.py | e3b0c44298fc |
| gadget/core.py | gadget/core.py | ef42eae5b9c2 |
| gadget/dense_render.py | gadget/dense_render.py | 1d632095a7c6 |
| gadget/goals.py | gadget/goals.py | e35d6a173d28 |
| gadget/hard_goals.py | gadget/hard_goals.py | f9778e6ee857 |
| gadget/prompt.py | gadget/prompt.py | f6967bffb9d9 |
| gadget/render.py | gadget/render.py | a7ce879ac41a |
| gadget/reward.py | gadget/reward.py | e82829f32b39 |
| gadget/tasks.py | gadget/tasks.py | 7ad49993ade3 |
| sim_server.py | sim_server.py | 99db997964ef |
| rl/train_gadget.py | rl/train_gadget.py | 725b077f2a2d |
| rl/sft_gadget.py | rl/sft_gadget.py | 73613b3b0046 |
| rl/sim_client.py | rl/sim_client.py | 540984d53627 |
| rl/tiny.py | rl/tiny.py | 031631723288 |
| rl/bf16_remainder.py | rl/bf16_remainder.py | 16427464f12e |
| rl/fp32_master.py | rl/fp32_master.py | 301cd00a90a3 |
| rl/requirements-tunix.txt | rl/requirements-tunix.txt | 16868bad6a83 |
| rl/test_sim_client.py | rl/test_sim_client.py | fdc61f2016b8 |
| rl/test_sim_parallel.py | rl/test_sim_parallel.py | 0afde144d447 |
| rl/test_bf16_remainder.py | rl/test_bf16_remainder.py | e4114100ff11 |
| rl/test_tiny_e2e.sh | rl/test_tiny_e2e.sh | 65cc5179bdd1 |
| builders/make_goals.py | make_goals.py | d33e3ac56fa0 |
| builders/make_hard_goals.py | make_hard_goals.py | ae66b0f28cdd |
| builders/build_goals_v3.py | build_goals_v3.py | 927b5679ace4 |
| builders/build_sft.py | build_sft.py | afc7453d0d2a |
| builders/search.py | search.py | bc7fc60f3197 |
| gemini/gemini_gen.py | gemini_gen.py | 8aa950865712 |
| analysis/heldout_table.py | analysis/heldout_table.py | 0b8336308fe4 |
| analysis/grpo_curve.py | analysis/grpo_curve.py | 607ba1743f0a |
| data/goals_v2.jsonl | data/goals_v2.jsonl | e15fc70962f3 |
| data/goals_v3.jsonl | data/goals_v3.jsonl | bb086cfead28 |
| data/sft_v2.jsonl | data/sft_v2.jsonl | e0d332926529 |
| patches/tunix/0001-peft_trainer-jit-LoRA-steps-with-the-frozen-base-as-.patch | patches/tunix/0001-peft_trainer-jit-LoRA-steps-with-the-frozen-base-as-.patch | 90caed9d00b9 |
| patches/tunix/0002-rl_cluster-share-a-LoRA-actor-s-weights-with-a-coloc.patch | patches/tunix/0002-rl_cluster-share-a-LoRA-actor-s-weights-with-a-coloc.patch | cf20bfe0c49f |
| patches/tunix/0003-vanilla_v2-optional-fixed-KV-cache-size-per-device.patch | patches/tunix/0003-vanilla_v2-optional-fixed-KV-cache-size-per-device.patch | 85c7b0f0e3e7 |
| patches/tunix/0004-gemma4-register-the-26B-A4B-and-31B-instruction-tune.patch | patches/tunix/0004-gemma4-register-the-26B-A4B-and-31B-instruction-tune.patch | 82ebb5482078 |
| patches/tunix/0005-gemma4-MoE-optional-LoRA-on-the-routed-experts.patch | patches/tunix/0005-gemma4-MoE-optional-LoRA-on-the-routed-experts.patch | 669e619e0dbe |
| patches/tunix/0006-rl_cluster-chunk-the-reference-model-s-logps-like-th.patch | patches/tunix/0006-rl_cluster-chunk-the-reference-model-s-logps-like-th.patch | f5869e4a8660 |
| scripts/vm/setup.sh | scripts/vm26b_setup.sh | d19c49df19a3 |
| scripts/vm/sft.sh | scripts/vm26b_sft.sh | 6e3a5642bb5f |
| scripts/vm/grpo.sh | scripts/vm26b_queue.sh | 9a38c9345e20 |
| scripts/vm/grpo2.sh | scripts/vm26b_grpo2.sh | c7f02e16832f |
| scripts/vm/ckpt_eval.sh | scripts/vm26b_ckpt_eval.sh | 1cc8511245c7 |
| results/raw/v6e8-2026-12-18/eval_base_heldout/episodes.jsonl | runs/vm/eval_base_heldout/episodes.jsonl | 8f7702fdbdb6 |
| results/raw/v6e8-2026-12-18/eval_base_heldout/steps.jsonl | runs/vm/eval_base_heldout/steps.jsonl | 203e8a977476 |
| results/raw/v6e8-2026-12-18/eval_base_heldout/events.jsonl | runs/vm/eval_base_heldout/events.jsonl | 34e93ff4329d |
| results/raw/v6e8-2026-12-18/eval_sft2s50_heldout/episodes.jsonl | runs/vm/eval_sft2s50_heldout/episodes.jsonl | d61ca61bc7f3 |
| results/raw/v6e8-2026-12-18/eval_sft2s50_heldout/steps.jsonl | runs/vm/eval_sft2s50_heldout/steps.jsonl | 96de225fe536 |
| results/raw/v6e8-2026-12-18/eval_sft2s50_heldout/events.jsonl | runs/vm/eval_sft2s50_heldout/events.jsonl | b5262cf68ae9 |
| results/raw/v6e8-2026-12-18/eval_sft2s100_heldout/episodes.jsonl | runs/vm/eval_sft2s100_heldout/episodes.jsonl | f39e77f72e75 |
| results/raw/v6e8-2026-12-18/eval_sft2s100_heldout/steps.jsonl | runs/vm/eval_sft2s100_heldout/steps.jsonl | 355b8a33e261 |
| results/raw/v6e8-2026-12-18/eval_sft2s100_heldout/events.jsonl | runs/vm/eval_sft2s100_heldout/events.jsonl | 396ec0b946d1 |
| results/raw/v6e8-2026-12-18/eval_sft2_heldout/episodes.jsonl | runs/vm/eval_sft2_heldout/episodes.jsonl | 48cf04abe44f |
| results/raw/v6e8-2026-12-18/eval_sft2_heldout/steps.jsonl | runs/vm/eval_sft2_heldout/steps.jsonl | 8b4d42040077 |
| results/raw/v6e8-2026-12-18/eval_sft2_heldout/events.jsonl | runs/vm/eval_sft2_heldout/events.jsonl | 9940664d1756 |
| results/raw/v6e8-2026-12-18/eval_grpo1s50_heldout/episodes.jsonl | runs/vm/eval_grpo1s50_heldout/episodes.jsonl | 90977c8aa322 |
| results/raw/v6e8-2026-12-18/eval_grpo1s50_heldout/steps.jsonl | runs/vm/eval_grpo1s50_heldout/steps.jsonl | 5edb710b0705 |
| results/raw/v6e8-2026-12-18/eval_grpo1s50_heldout/events.jsonl | runs/vm/eval_grpo1s50_heldout/events.jsonl | 4aeb74872782 |
| results/raw/v6e8-2026-12-18/eval_grpo1s100_heldout/episodes.jsonl | runs/vm/eval_grpo1s100_heldout/episodes.jsonl | d28fddb0b84f |
| results/raw/v6e8-2026-12-18/eval_grpo1s100_heldout/steps.jsonl | runs/vm/eval_grpo1s100_heldout/steps.jsonl | d6cd7a736d19 |
| results/raw/v6e8-2026-12-18/eval_grpo1s100_heldout/events.jsonl | runs/vm/eval_grpo1s100_heldout/events.jsonl | 07fd6868ab8d |
| results/raw/v6e8-2026-12-18/eval_grpo1s100_fast/episodes.jsonl | runs/vm/eval_grpo1s100_fast/episodes.jsonl | e7c00da85312 |
| results/raw/v6e8-2026-12-18/eval_grpo1s100_fast/steps.jsonl | runs/vm/eval_grpo1s100_fast/steps.jsonl | 43a0e11ba9a2 |
| results/raw/v6e8-2026-12-18/eval_grpo1s100_fast/events.jsonl | runs/vm/eval_grpo1s100_fast/events.jsonl | e9d0861c8e05 |
| results/raw/v6e8-2026-12-18/eval_grpo2s30_heldout/episodes.jsonl | runs/vm/eval_grpo2s30_heldout/episodes.jsonl | e2372e7cd184 |
| results/raw/v6e8-2026-12-18/eval_grpo2s30_heldout/steps.jsonl | runs/vm/eval_grpo2s30_heldout/steps.jsonl | 7ef684790209 |
| results/raw/v6e8-2026-12-18/eval_grpo2s30_heldout/events.jsonl | runs/vm/eval_grpo2s30_heldout/events.jsonl | afcdd443c71d |
| results/raw/v6e8-2026-12-18/eval_grpo2s50_heldout/episodes.jsonl | runs/vm/eval_grpo2s50_heldout/episodes.jsonl | a35307ea31e9 |
| results/raw/v6e8-2026-12-18/eval_grpo2s50_heldout/steps.jsonl | runs/vm/eval_grpo2s50_heldout/steps.jsonl | 036422368f11 |
| results/raw/v6e8-2026-12-18/eval_grpo2s50_heldout/events.jsonl | runs/vm/eval_grpo2s50_heldout/events.jsonl | c4730f501bc8 |
| results/raw/v6e8-2026-12-18/eval_grpo2s60_heldout/episodes.jsonl | runs/vm/eval_grpo2s60_heldout/episodes.jsonl | 96b867a1e261 |
| results/raw/v6e8-2026-12-18/eval_grpo2s60_heldout/steps.jsonl | runs/vm/eval_grpo2s60_heldout/steps.jsonl | 70e82a87d7bf |
| results/raw/v6e8-2026-12-18/eval_grpo2s60_heldout/events.jsonl | runs/vm/eval_grpo2s60_heldout/events.jsonl | 777b325b4ad7 |
| results/raw/v6e8-2026-12-18/grpo1/episodes.jsonl | runs/vm/grpo1/episodes.jsonl | a84d794ec53f |
| results/raw/v6e8-2026-12-18/grpo1/steps.jsonl | runs/vm/grpo1/steps.jsonl | 9ca2aac8c584 |
| results/raw/v6e8-2026-12-18/grpo1/events.jsonl | runs/vm/grpo1/events.jsonl | 094cbb572b6c |
| results/raw/v6e8-2026-12-18/grpo2/episodes.jsonl | runs/vm/grpo2/episodes.jsonl | 95c3e7b2e330 |
| results/raw/v6e8-2026-12-18/grpo2/steps.jsonl | runs/vm/grpo2/steps.jsonl | 3f17fc561463 |
| results/raw/v6e8-2026-12-18/grpo2/events.jsonl | runs/vm/grpo2/events.jsonl | ddfcff7857c1 |
| results/raw/v6e8-2026-12-18/sft2r/events.jsonl | runs/vm/sft2r/events.jsonl | 237394dcb175 |
| results/raw/v6e8-2026-12-18/sft2r/example.txt | runs/vm/sft2r/example.txt | ad4b1693848e |
| results/raw/gemini-2026-12-18/flash_turn1.jsonl | runs/heldout_gflash.jsonl | fe044e8f6d05 |
| results/raw/gemini-2026-12-18/flash_turn1.heldout.json | runs/heldout_gflash.heldout.json | 6add0f943f51 |

## Made in this repo, not copied

| file | made by |
|---|---|
| results/raw/gemini-2026-12-18/flash_turn1.scored.jsonl | `gemini/score_turn1.py` on flash_turn1.jsonl with data/goals_v2.jsonl (CPU Kinetix, same scorer as the Gemma evals) |
| archive/research-post/e12_cancelled/ (was results/raw/gemini-2026-12-18/e12_cancelled/) | `flash_turn2.py` (archived next to it), stopped when the owner cancelled E12 (see its README) |
| results/raw/render/picked_dense.json | `DENSE=1 ONLY=<episodes> analysis/geometry_dump.py` on the GRPO step 50 eval's Tunix trajectory logs (from the bucket; not in the repo), every 5th simulator step, for the rollout figure and the cover. A full pass over all 576 logs (7 MB, kept out of git) re-simulated 74.1% (near) and 18.1% (C), as in the eval |
| results/probe/leakage.txt | `results/probe/leakage.py` on the probe folder (Phase 1 check) |
| results/*.tsv, docs/results.md AUTO blocks | `analysis/summary.py` |

## Removed in the trim (2026-12-19)

`gadget/render.py`, `gadget/dense_render.py`, `analysis/heldout_table.py` and
`analysis/grpo_curve.py` (rows above) were removed: nothing in the repo used them, and
`analysis/summary.py` builds the tables they printed. The other Phase 1 checks in `results/probe/`
went too; their numbers are in the AUTO tables of `docs/results.md`. All of them are in commit
798933b.
