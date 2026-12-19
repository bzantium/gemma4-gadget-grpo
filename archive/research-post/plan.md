# Experiment plan

The experiments ran 2026-12-17 to 12-18 in the probe (`the probe working folder`,
history in `runs/journal.txt`, eval outputs in `runs/vm/*`, mirror and checkpoints in
`gs://$GCS_BUCKET/runs/` and `/ckpt/`). This plan maps each hypothesis to what
already decides it, and lists the few gaps that would change the post.

Eval protocol for every held-out row: goals_v2 held-out splits, 27 held-out-seed goals (9 jittered
variants each of A5, B4, D3; n=216 episodes) and 45 family-C goals (C1-C5; n=360), 8 samples per
goal at temperature 1, max 2 turns, success = a green object touches blue before red. Checkpoint
pick rule (owner, 2026-12-18 04:25Z and 07:34Z, before the final evals): pick on seeds only, the
earliest checkpoint unless another is more than about 3 points higher; C reported once for the
pick. The seeds-only rule was written at 04:25Z, five minutes after grpo1-50's eval (seeds and C)
was seen at 04:20Z, and before every other final eval; the post says so (P1-1). The 27 seed goals
are variants of 3 tasks and the 45 C goals of 5 tasks: every aggregate is shown with its per-task
numbers, and the goal-clustered SE is a lower bound (P1-3).

| id | question (hypothesis) | serves | where | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---|---:|---:|---|
| E1 | baselines: how good are base Gemma and Gemini Flash? | "A gadget is a JSON file": base 10.2/11.4, Flash 28.7/62.2 | body | T1 | eval_base_heldout; heldout_gflash (Flash 3.8, thinking low, 1 turn) | 2-turn and turn-1 success, seeds and C | 1 (8 samples/goal) | 0 | done: results/probe/heldout_table.txt, gemini_flash_heldout_turn1.json |
| E2 | H1: SFT helps seeds, not C | "Copying the teacher narrowed it" | body | T1 | sft2 (1,688 pairs: Flash answers + search wins, attn + dense MLP LoRA) at steps 50/100/200 | 2-turn seeds, C | 1 per ckpt | 0 | done: heldout_table.txt (seeds 30.1/31.5/36.1, C 7.5/3.9/6.1) |
| E3 | H2: GRPO 50 steps lifts seeds by >20 points | "Fifty steps" (core, main figure) | body | T1 | grpo1 from sft2 + expert LoRA r16 (B=0), goals_v2 train (87 goals), 8 goals x 8 samples | 2-turn seeds, per task | 1 RL run | 0 | done: 74.1 (A5 93.1, B4 63.9, D3 65.3), SE 3.5 by goal |
| E4 | H3: the gain is physics, not format | "Fifty steps": one sentence and a column | body | T1 | same evals | turn-1 valid %, success among valid | - | 0 | done: results/probe/validity.txt (seeds 12.6 base, 32.7 SFT2, 53.0 GRPO-50; C 11.9, 4.5, 7.4) |
| E5 | H4: past saturation, held-out falls; grpo2's C is shown as logged, not picked (P1-1) | "The training set ran out of signal" and "A new family" | body | T2 | grpo1 step 100; grpo2 (goals_v3, 61 harder goals, dynamic sampling) steps 30/50/60 | 2-turn seeds per task; zero-advantage share; train success | 1 run each | 0 | done: heldout_table.txt, zero_adv.txt, train_curves.txt |
| E6 | H5: turn 2 uses the sim feedback | "A new family, and what a second look is worth" | body | T3 | turn-1 pass@2 (unbiased, from 8 samples per goal) vs 2-turn success, same eval files, paired | 2-turn minus pass@2, goal-clustered paired SE | - | 0 | done: results/probe/paired_passk.txt (pick: seeds +2.1 SE 2.8, C +5.0 SE 1.8; SFT2 and grpo2 seeds -5 to -6); repo support: se_pass2.txt, turn2.txt |
| E7 | H6: Gemma's first try beats Flash on seeds, not on C | "A new family" and the summary | body | T3 | E1 and E3 turn-1 columns | turn-1 success | - | 0 | done: seeds 52.8 vs 28.7, C 7.2 vs 62.2 |
| E8 | H7: 8 sim servers, same rewards, faster step | "Eight simulators on one host" | repo (one paragraph in body) | T4 | rl/test_sim_parallel.py; grpo1 resume at step 50 | wall s/step; reward mismatches | 1 | 0 | done: journal 03:35Z, 04:52Z (0 mismatches on 256 answers; 66-76 to 46-62 s; eval 27 to 11-15 min) |
| E9 | noise floor of the headline | one clause in "how it was measured" | repo | T1 | goal-clustered bootstrap over the 27/45 goals | SE, 95% CI | - | 0 | done: se_pass2.txt |
| E10 | leakage: are held-out tasks in any training data? | "how it was measured" | repo | T1 | SFT pairs and goals_v2/v3 train goals by seed | count from held-out seeds | - | 0 | done: leakage.txt (0); goals_v3 min scene distance 0.333 to held-out (journal 05:10Z) |
| E11 | RL seed variance: would another GRPO seed also reach about 74? | the headline number and "Fifty steps" | repo (a range in body if it differs) | T1 | rerun grpo1's recipe with seed 2 to step 50 from sft2, 8 sim servers, then the fast held-out eval (no eval re-sample, P1-9). Rule written now (P1-6): seed-2 seeds 2-turn within 7 points of 74.1, the post gives both numbers as a range and keeps its sentences; 60-67, the headline becomes the range with "two RL seeds"; under 60, stop and ask (the promise changes). C is reported for both seeds | 2-turn seeds (per task) and C | 1 more run | 2.5 | cancelled by owner 2026-12-18 (TPU requests deleted before any node; cost 0); the post states one RL seed, with GRPO-2's 72-76 and the goal SE 3.5 |
| E12 | does a stronger model use the feedback turn? | "what a second look is worth": whether the finding is about Gemma or about the feedback text | repo (one sentence in body) | T3 | reuse Flash's 576 turn-1 texts (probe runs/heldout_gflash.jsonl), simulate them locally with the same sim and feedback text (via ~/.local/bin/heavy), call Flash only for turn 2 on the failures (P1-7); needs a new driver (about 1 h of coding, CPU) | 2-turn minus turn-1 pass@2, paired | 1 | 0 TPU | cancelled by owner 2026-12-18 after 82 of 290 calls (USD 0.45; partial output unused, results/raw/gemini-2026-12-18/e12_cancelled/); the post states Flash's first turn only |
| E14 | H8: did GRPO reach new designs or sharpen known ones? | "A new family" and one takeaway | body (one sentence) | T3 | unbiased pass@1/2/4/8, turn 1 and 2 turns, every checkpoint (P1-4) | pass@k | - | 0 | done: results/probe/paired_passk.txt |
| E13 | mesh and layout A/B, packing | none | out | T4 | runs/ab, runs/ab2 | - | - | 0 | parked: notes.md |

## The first things a skeptic asks, and the answer on file

| question | answer now | gap |
|---|---|---|
| How many eval samples, what SE? | 216 (seeds) and 360 (C) episodes, 8 per goal; goal-clustered SE 3.5 and 3.0 points at the pick; differences under about 7 points between checkpoints are not claims | none (E9) |
| One RL run: is 74 a lucky seed? | unknown; grpo2 30/50 (72.2, 75.9) started from grpo1-50, so it is not an independent seed | E11 (USD 27-33) or one limitation sentence |
| Only 3 held-out seed tasks? | yes: 27 variants of A5, B4, D3 (B4 is close to B1); per-task numbers shown, SE called a lower bound | none (P1-3) |
| Would few-shot Flash close the gap without RL? | not measured; the prompt already has one worked example; Flash was also the SFT teacher | limitation sentence in the repo (P1-5, dropped) |
| Train and held-out leakage? | none by seed; the first split (jittered variants of train seeds) was found leaky on 12-18 and replaced before any reported number | none (E10) |
| A strong-model baseline? | Gemini 3.8 Flash, one try, thinking low: seeds 28.7, C 62.2. It also wrote most SFT answers (the teacher) | E12 adds its 2-turn number |
| Format-following or physics? | seeds: physics (success among valid designs 12.6 to 53.0). C: mostly validity and the second turn | none (E4) |
| Does the second turn read the simulation? | paired against a fresh try: no on seeds (+2.1, SE 2.8 at the pick; -5 to -6 at SFT2 and grpo2), yes on C at the pick (+5.0, SE 1.8) | E12 for a stronger model |
| Did RL find new designs or just sample known ones better? | seeds: sharpened (pass@8 96.3 at SFT2); C: new ones (pass@8 37.8 to 57.8) | none (E14) |
| Was the checkpoint picked on the test? | the rule picks on seeds only and was written after grpo1-50's eval was seen (04:20Z vs 04:25Z), before every other final eval; C reported once for the pick. grpo2-30 had a higher C (30.3) and the post shows it as logged, not picked | none |
| Turn-2 feedback prompt and reward shaping | in the repo (prompt text, reward.py); the post shows one feedback message | text only |

## Compute

- Spent so far (outside this cap): Gemma TPU about USD 200 of the USD 250 cap (the Gemma
  runner's final spend summary is pending; journal lists every node: v6e-1 spot 32 min, v6e-8
  flex-start nodes 12-17 22:46Z to 12-18 02:57Z, 12-18 01:49Z to the grpo2 end, 10:12-11:51Z,
  12:51-13:27Z). Gemini USD 30.20 of the USD 70 cap (`runs/gemini_ledger.jsonl`, 3,306 rows).
- **Outcome (2026-12-18):** the owner cancelled E11 (cost 0) and E12 (USD 0.45 spent). Gemini
  total USD 30.65 of 70. No more compute in this run.
- Proposed for this run (superseded): E11 on one v6e-8 flex-start slice, at most 2.5 h (setup and pulling sft2
  from GCS 0.3, first compile 0.6, 48 warm steps at 46-62 s 0.8, one fast eval with its compile
  0.35, adapter export and margin 0.45; journal 02:52Z and 06:15Z for the compile and eval times),
  USD 27-33 at USD 10.8-13 per hour: cap USD 35, leaving about USD 15 of the Gemma budget. E12 at
  most USD 6 Gemini (turn 2 only).
- If flex-start capacity doesn't come within a day, E11 drops to one limitation sentence ("one RL
  seed") and the post goes ahead.
- Everything else is CPU analysis of files on disk.

## Figures

| id | figure | data | where |
|---|---|---|---|
| G1 | the two-turn loop: prompt, JSON design, simulator, feedback text, second design (diagram) | prompt.py, one real episode from GCS trajectories | body, "A gadget is a JSON file" |
| G2 | held-out 2-turn success by stage (base, SFT2, GRPO-50 picked, GRPO-100, grpo2-30 and grpo2-60), seeds vs C, Flash turn-1 as reference marks, the pick marked (main figure; P1-8) | heldout_table.txt, gemini json | body, core |
| G3 | per task at the pick: A5, B4, D3, C1-C5, base vs GRPO-50 vs Flash | heldout_table.txt | body, "A new family" |
| G4 | training signal: zero-advantage share and train success per 10 steps, grpo1 and grpo2 | zero_adv.txt, train_curves.txt | body, "ran out of signal" |
| G5 | real rollouts: one held-out success and one C failure as frame strips | GCS tensorboard/trajectories conversation_text + gadget/render.py | body, core |
| G6 | 2-turn vs turn-1 pass@2 per checkpoint, paired | paired_passk.txt | repo (docs/results.md table); one body sentence (P1-10) |

## Repo plan: migrating from the probe

The probe stays where it is, untouched. The companion repo copies, never moves:

- `gadget/` (tasks, goals, prompt, reward, render), `rl/` (train_gadget.py, sft_gadget.py,
  sim_client.py, sim_server.py, tests), `patches/` (Tunix 0001-0006 from the probe's `patches/tunix/` on google/tunix `2134a9176`;
  0007 was dropped in probe commit 4a2ea09 in favour of a fix in train_gadget.py), the SFT and goal builders (build_sft.py, make_goals.py, make_hard_goals.py,
  build_goals_v3.py, gemini_gen.py, search.py), and `analysis/` (heldout_table.py, grpo_curve.py)
  plus this run's `results/probe/*.py`.
- Data: `data/goals_v2.jsonl`, `goals_v3.jsonl`, `sft_v2.jsonl` (18 MB in all; check licences of
  Gemini outputs before going public).
- Results: `results/raw/v6e8-2026-12-18/<run>/` gets each eval's `episodes.jsonl`, `steps.jsonl`
  and `events.jsonl` (not adapters, logs with host names, or tensorboard dirs); a
  `results/raw/PROVENANCE.md` maps each folder to its probe path, GCS path, probe git SHA (0db40fa
  at the copy), and the journal line that made it. `analysis/summary.py` gets tables for
  held-out success, validity, pass@2 and zero-advantage, writing the AUTO blocks in
  `docs/results.md`; the template's `bench/example.py` and its table go.
- VM scripts (`scripts/vm26b_*.sh`) are copied with host names, project ids and bucket names
  replaced by variables; `scripts/check_secrets.sh` runs before every commit.
- Checkpoints and adapters stay in GCS and are not linked publicly.
