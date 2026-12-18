# Known issues

- **Stale constants in `gadget/tasks.py`:** `TRAIN_FAMILIES = ("A", "B", "C")` and
  `HELDOUT_FAMILIES = ("D",)` are from the first survey on the 20 hand-made tasks. Every run in
  this repo passes `--goals data/goals_v2.jsonl` (or `goals_v3.jsonl`) and selects by the goal
  file's `split` field, where families A, B and D train and family C plus A5, B4, D3 are held out.
  Running `rl/train_gadget.py` without `--goals` falls back to the old constants.
- **`scripts/vm/grpo2.sh` header comment** says GRPO-2 starts from GRPO step 100; it starts from
  step 50 (`INIT` in the same script, and `init_lora` in
  `results/raw/v6e8-2026-12-18/grpo2/events.jsonl`). The first GRPO-2 start did load the wrong
  adapter and was stopped during compile (docs/results.md, "Failed and dead-end runs").
- **GRPO step labels after a resume:** in `results/raw/v6e8-2026-12-18/grpo1/episodes.jsonl` the
  steps after the step-50 resume are stored with 50 added (fixed in `rl/train_gadget.py` for later
  runs); `analysis/summary.py` subtracts it.
- **Packing on TPU:** `--packing` exists in `rl/train_gadget.py` but its logprob match was checked
  on CPU only; no result here uses it.
- **Scripts in `scripts/vm/`** expect the VM layout `~/gadget/{probe,venv_tunix,venv_k,runs}` and
  the environment variables `GCS_BUCKET` and `GCP_PROJECT`.

## One-off parts of the VM scripts (kept as they ran)

- `scripts/vm/setup.sh` installs Tunix from `~/gadget/tunix-gadget-26b.tar.gz`; its header still
  names the session's smoke test and report, which are not in this repo. Build the tarball from
  upstream Tunix and `patches/tunix/` as the README shows.
- `scripts/vm/grpo2.sh` first waits for the session's stop-at-100 script and rebuilds
  `data/goals_v3.jsonl` from a probe run that is not in the repo; run it with `SKIP_PREP=1`.
- `scripts/vm/ckpt_eval.sh` (GRPO-2 steps 50 and 60) waits for an optimizer benchmark that ran on
  the same VM and has a clock cutoff (09:05Z); remove both before reuse. `scripts/vm/eval.sh` runs a
  single held-out eval with the logged arguments.
