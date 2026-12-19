# Trim table

research-repo's trim on the final post (`_posts/2026-12-31-gemma4-gadget-grpo.md`, blog PR #120),
on branch `trim` from `main` 798933b. Nothing here is deleted or archived on `main` until the owner
merges this PR.

**Reference trace.** The post links into the repo once: `#reproduce` (README heading "Reproduce").
Every post number comes from an AUTO table in `docs/results.md`, built by `analysis/summary.py`
from `results/raw/` (each TSV row names its source file); the figures come from
`analysis/plots.py` on the TSVs and `results/raw/render/picked_dense.json`. The SFT data counts
(1,688 = 721 + 967) come from `data/sft_v2.jsonl`; "no held-out task in any training data" from
`results/probe/leakage.txt`, which `docs/results.md` links. README and `docs/results.md` links were
traced the same way.

## Counts and sizes (tracked files)

| | files | bytes |
|---|---:|---:|
| before | 175 | 15,494,593 |
| keep in place | 129 | 15,123,487 |
| archive (to `archive/research-post/`) | 27 | 197,562 |
| delete | 19 | 173,544 |
| after (kept + archive, plus this table and `INDEX.md`) | 158 | about 15.33 MB |

Large raw data: `data/sft_v2.jsonl` (7.57 MB) stays by the owner's choice (SFT data in the repo);
the run outputs (`results/raw/`, 5.08 MB) stay, since every table row cites one of them. The 7 MB
full render dump was already kept out of git.

## Rows

| path | action | reason | files | bytes |
|---|---|---|---:|---:|
| `README.md`, `LICENSE`, `.gitignore`, `pyproject.toml`, `uv.lock` | keep | post links `#reproduce`; env pins | 5 | 212,507 |
| `gadget/` core, goals, hard_goals, prompt, reward, tasks, `__init__` | keep | task, loader, reward and feedback behind every run | 7 | 51,050 |
| `gadget/render.py`, `gadget/dense_render.py` | delete | PIL frame strips and a TPU renderer benchmark from the probe; nothing imports them, no figure uses them (figures use `analysis/geometry_dump.py` + `scene.py`) | 2 | 8,702 |
| `sim_server.py` | keep | the simulator process for every run | 1 | 1,676 |
| `rl/` (train_gadget, sft_gadget, sim_client, tiny, fp32_master, bf16_remainder, requirements, tests) | keep | SFT and GRPO drivers and what they import; CPU tests; hash-covered in PROVENANCE | 11 | 93,762 |
| `builders/` | keep | goals_v2/v3 and SFT data builders ("Copying the teacher", "ran out of signal") | 5 | 30,661 |
| `data/goals_v2.jsonl`, `data/goals_v3.jsonl` | keep | train and held-out goals, GRPO-2 goals | 2 | 344,144 |
| `data/sft_v2.jsonl` | keep | the 1,688 SFT pairs (owner's choice to keep) | 1 | 7,574,819 |
| `patches/tunix/` | keep | README "Reproduce" builds Tunix from them | 6 | 50,633 |
| `gemini/gemini_gen.py`, `gemini/score_turn1.py` | keep | Flash baseline (README "Reproduce") | 2 | 10,256 |
| `gemini/flash_turn2.py`, `results/raw/gemini-2026-12-18/e12_cancelled/` | archive | E12 (Flash second turn), cancelled by the owner after 82 calls; no table or post number uses it; kept for the USD 0.45 spend record and to resume E12 in a later update | 5 | 112,729 |
| `scripts/run_all.sh`, `scripts/check_secrets.sh` | keep | tables and figures in one command; secret scan | 2 | 1,596 |
| `scripts/vm/` | keep | the run scripts that produced every raw file | 6 | 16,509 |
| `scripts/cover_pilot.py` | keep | script of the chosen (Gemini) cover | 1 | 4,129 |
| `scripts/import_probe.py` | keep | wrote `results/raw/PROVENANCE.md` (provenance tool, ledger D4-8) | 1 | 7,542 |
| `analysis/summary.py`, `plots.py`, `scene.py`, `geometry_dump.py`, `cover.py` | keep | results pipeline, figures, render dump, code-drawn covers | 5 | 42,284 |
| `analysis/heldout_table.py`, `analysis/grpo_curve.py` | delete | probe-era tables, superseded by `summary.py` (heldout, train_signal); nothing links them | 2 | 2,725 |
| `results/*.tsv`, `results/README.md` | keep | every post number | 12 | 16,692 |
| `results/raw/PROVENANCE.md` | keep | where each raw file came from | 1 | 9,336 |
| `results/raw/v6e8-2026-12-18/eval_*` (10 evals) | keep | rows of the held-out, per-task, validity, coverage, second-turn tables (the fast eval is the fast-path check row) | 30 | 1,532,479 |
| `results/raw/v6e8-2026-12-18/grpo1/`, `grpo2/` | keep | training signal, signal left, step times | 6 | 2,307,690 |
| `results/raw/v6e8-2026-12-18/sft2r/` | keep | settings of the SFT step 50/100 rows (env.tsv) | 2 | 4,790 |
| `results/raw/gemini-2026-12-18/flash_turn1*` | keep | Flash baseline rows; thinking tokens | 3 | 452,674 |
| `results/raw/render/picked_dense.json` | keep | rollout figure and code-drawn covers | 1 | 775,625 |
| `results/probe/leakage.py`, `leakage.txt` | keep | `docs/results.md` "Splits" links it (no held-out task in training data) | 2 | 1,845 |
| `results/probe/` other checks (heldout_table, paired_passk, se_pass2, turn2, validity, zero_adv, train_curves, gemini_flash_heldout_*) | delete | Phase 1 checks on the probe's layout, superseded by the AUTO tables (same numbers: heldout, second_turn, coverage, validity, second_turn_after, train_signal); the Flash json duplicates `flash_turn1.heldout.json`; nothing outside the state files links them | 14 | 20,503 |
| `docs/results.md`, `docs/known_issues.md` | keep | all numbers; known issues | 2 | 28,437 |
| `docs/figures/` journey, loop, per_task, rollouts, signal (light and dark) | keep | the post's five figures, README picture | 10 | 1,398,114 |
| `docs/figures/cover_candidate_{a,b,c}.png` | keep | code-drawn alternates from `analysis/cover.py` (`run_all.sh` rebuilds them); the blog keeps B and C (`img/posts/20261231/cover-b.png`, `cover-c.png`), A was the cover until the Gemini image | 3 | 150,954 |
| `docs/figures/covers.png` | delete | contact sheet of the three candidates, a duplicate; gitignored so `run_all.sh` does not bring it back | 1 | 141,614 |
| `docs/brief.md`, `plan.md`, `ledger.md`, `journal.md`, `notes.md`, `phase.md`, `cover.md` | archive | research-post state files (cover.md: the chosen cover's model, cost and prompt) | 7 | 54,494 |
| `docs/reviews/` (P1, E2, D3, D4, F1-F3, R5, R6) | archive | review records, phase-gate evidence | 15 | 30,339 |
| `tests/` | keep | the pipeline test | 2 | 3,283 |

## Edits that come with it

- README: a "What's here" map (post section -> script -> raw file), Layout without the state files.
- `docs/results.md` (hand-written text only): the E12 path and `docs/notes.md` point into
  `archive/research-post/`. AUTO blocks unchanged.
- `results/README.md`, `results/raw/PROVENANCE.md`: E12 and probe paths, and a note on the files
  this trim removed. Hash-covered files (trainer, run scripts, builders) stay byte-identical.
- `.gitignore`: `docs/figures/covers.png`.

## For the owner

- The blog post needs no link change (`#reproduce` stays).
- Rows to reconsider: `gadget/dense_render.py` (a working TPU renderer, unused here), E12 archive
  versus delete, cover candidate A.
