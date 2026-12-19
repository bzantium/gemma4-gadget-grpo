# results/

- `raw/v6e8-2026-12-18/<run>/`: what each Gemma run on the TPU v6e-8 wrote, never edited by hand:
  `episodes.jsonl` (one line per episode: goal, final success and reward, and per turn the
  success, the simulator stage and the token count), `steps.jsonl` (timings per step) and
  `events.jsonl` (the run's arguments and events). Evals are `eval_*`; `grpo1`, `grpo2` and `sft2r`
  are training runs.
- `raw/gemini-2026-12-18/`: Gemini Flash's first answers on the same held-out prompts
  (`flash_turn1.jsonl`) and their scores (`flash_turn1.scored.jsonl`). The cancelled second-turn
  run (E12) is in `archive/research-post/e12_cancelled/`.
- `raw/render/`: real episodes re-simulated into per-frame geometry for the figures and cover.
- `raw/PROVENANCE.md`: where every raw file came from.
- `*.tsv`: tables built by `analysis/summary.py` (each row names its source file); `env.tsv` has
  each Gemma run's settings.
- `probe/leakage.*`: the leakage check run while planning the post (no held-out task in the SFT
  data or the GRPO goals), with its script, on the original working folder's layout.
