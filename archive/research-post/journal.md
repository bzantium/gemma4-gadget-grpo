# Journal

## Round 0: Phase 0 and Phase 1 (intake, brief, plan), before step plan-review, 2026-12-18

- **Ran:** no hardware. Read the probe's journal, eval outputs and GCS mirror (read-only);
  recomputed every held-out number from `episodes.jsonl` (`results/probe/heldout_table.txt`);
  new CPU analyses: validity and success among valid designs, goal-clustered SE, turn-1 pass@2
  control, zero-advantage share, leakage by seed (`results/probe/`).
- **Compute:** 0 h this round. Before this run: Gemma TPU about USD 200 of 250 (runner's summary
  pending), Gemini USD 30.20 of 70.
- **Decisions:**
  - The pass@2 control changed the promise: the second turn adds little over a fresh try on
    held-out seeds (74.1 vs 72.0 at the pick), so the post's skill is first-try design for the
    practiced families, and the second turn becomes a finding, not the headline.
  - C at the pick (18.1) is reported as is; grpo2-30's higher C (30.3) is mentioned as logged, not
    picked, because the pick rule (seeds only) was set before the final evals.
  - Mesh and layout A/B parked (notes.md); one practical paragraph only.
  - Repo working name `gemma4-gadget-grpo`; the probe is copied, never moved (plan.md "Repo plan").
  - Second A/B slice (ab2, 12:51-13:27Z): TPU packing check failed on a splash block-size error
    (fixed locally in probe commit 0db40fa, never rerun on TPU), c2 fsdp8 OOM at train compile
    (123 GB HLO temporaries vs 31.2 GiB), c3 stopped by the owner. Packing is not claimed.
- **Next:** plan review, round 1 (P1).

## Round 1: Phase 1, step plan-review, 2026-12-18

- **Ran:** plan review P1 (lenses method, promise, scope as subagents; no Workflow tool in this
  session), skeptics on 9 merged gaps in 3 batches (text, experiment and code, scope). CPU only:
  `results/probe/paired_passk.py` (paired second-turn difference, pass@1/2/4/8).
- **Compute:** 0 h.
- **Review:** 10 gaps kept (1 high, 4 medium, 5 low), 1 refuted (park E12). Records in
  `docs/reviews/P1/` (merged.json, verdicts.json); ledger P1-1 to P1-10.
- **Decisions:**
  - P1-1 (high): promise reworded. "Not a better physicist" held only for the pick; grpo2 reached C
    25-30. The new promise: far better on practiced kinds (10 to 74, past Flash's first try), only
    a little better on a new kind (11 to 18 at the pick, 25-30 after grpo2, Flash 62). The post
    shows grpo2's C as logged, not picked, and says the pick rule was written five minutes after
    grpo1-50's eval was seen.
  - P1-2: the second turn, paired: worth about one fresh try on seeds, +5 on C at the pick only.
    Moved out of the promise into "A new family, and what a second look is worth".
  - P1-4: pass@k added (H8): GRPO sharpened on seeds, widened coverage on C. One body sentence.
  - P1-5 dropped: few-shot Flash is a side comparison; limitation sentence in the repo.
  - P1-6: E11 budget 2.5 h, USD 27-33, cap USD 35; decision rule written in plan.md before any run.
  - P1-7: E12 becomes turn-2-only Flash (USD 4-5, Gemini cap USD 6), needs a driver.
  - P1-8: "ran out of signal" trimmed to 380 words; G2 keeps grpo2-30 and -60.
  - Reread brief, plan, ledger, notes together: fixed C3/C5 wording (true at the pick only), the
    C success-among-valid sentence, the eval time (11-15 min), the cost line (style.md leaves
    costs out: owner question), and "what's left".
- **Next:** Gate A (send the brief, plan and proposed caps to the owner via the coordinator; wait).

## Round 2: Phase 2 (no runs) and start of Phase 3, steps gate-a to draft-review-1, 2026-12-18

- **Ran:** E12 started (Vertex AI, gemini-3.8-flash, turn 2 only), stopped on the owner's
  cancellation after 82 of 290 calls: USD 0.4464 (`results/raw/gemini-2026-12-18/e12_cancelled/ledger.jsonl`).
  E11 cancelled before any TPU (cost 0). Flash's 576 first answers rescored on CPU: 286 successes,
  same as the probe's file.
- **Compute:** TPU 0 h; Gemini USD 0.45 (total USD 30.65 of 70).
- **Decisions:** one RL seed stated as a limitation; Flash first turn only. Code and results
  migrated (`scripts/import_probe.py`, `results/raw/PROVENANCE.md`); summary.py rebuilt around the
  episodes; template bench/ removed (no timing workloads here). Patch 0007 does not exist in the
  final probe (dropped in 4a2ea09). No experiment rounds run, so exp-review boxes are skipped.
- **Next:** figures G1-G5, cover, draft on post/gemma4-gadget-grpo.

### E2 review (2026-12-18)
Lenses method, repro, scope on the migrated repo; skeptics on 7 high/medium gaps: 6 real (5
medium, 1 down to low), 1 refuted. Fixes were CPU-only: a reach table (goals solved against all
pre-RL samples), a task-clustered SE column, lr 0 for eval rows, partial-block counts. Readings
that changed: H8 (RL mostly sharpened, also on C: 1 new C goal at the pick), H5 (C second-turn
benefit exists at base, SFT removed it, RL restored it), H1 (C drop within task-level noise).
Private names moved out of the tree; commit f6a6690 still has them, so the history needs a squash
before going public. exp-review-2 skipped: no compute left by the owner's decision.

## 2026-12-18 Phase 4 to Gate B

- D4 skeptic confirmed four mediums (B4 lead came from SFT, "brought back", "longer training", "most is format"); all fixed in the post. Readers F2 and F3 on the rendered page; cover A's right panel changed twice (C3 ramp, then C1 miss, then C2-05 tower knocked away from the blue tile); F3 read success and failure from the cover alone.
- Repo review R5 (four lenses) and R6 (reproduce, publish): VM reader path (Tunix from patches, eval.sh, SKIP_PREP, DEADLINE), one-split guards and a test, plots skip missing runs, 7 MB render dump untracked, SFT replay and GRPO-2 resume documented, timing sources, private names and local paths scrubbed from the tree. History still holds them and two large files: a full rewrite (squash to one root commit or filter-repo with .scrub.json) waits for the owner.
- Trim deferred until the owner approves the post text at Gate B (trim.md runs after the blog PR is open).
- Gate B report sent to the coordinator.

## 2026-12-19 Trim (research-repo trim.md), branch `trim`

- **Trace:** the post links the repo once (`#reproduce`); every number goes through an AUTO table
  in `docs/results.md` to a `results/raw/` file; `results/probe/leakage.txt` is the only probe file
  a kept doc links. Table in `docs/trim.md` (first commit afca775).
- **Decisions:** keep 129 files (15,123,487 B), including `data/sft_v2.jsonl` (owner's choice) and
  all run outputs; archive 27 (197,562 B): the state files, `docs/reviews/`, `docs/cover.md`, and
  E12 (`gemini/flash_turn2.py`, `e12_cancelled/`); delete 19 (173,544 B): superseded probe checks,
  `analysis/heldout_table.py` and `grpo_curve.py`, unused `gadget/render.py` and
  `dense_render.py`, the cover contact sheet. Before 175 files, 15,494,593 B.
- **phase.md:** exp-review-2 marked skipped (`[-]`, the reason was already there), blog-pr ticked
  with PR #120, github header filled.
- **Verify** (on `trim` after the apply commit 5b6a204, then again after the archive moves):
  `uv run pytest -q` 4 passed; `scripts/check_secrets.sh` 0 history hits, 0 working-tree hits
  (`.scrub.json` private-name patterns: 0 hits in tracked files); reproduce dry-run: `uv sync
  --locked --dry-run` no changes, `bash -n` on `scripts/run_all.sh`, `scripts/vm/*.sh` and
  `rl/test_tiny_e2e.sh` clean, `gemini/gemini_gen.py --help` runs, every repo path in the README's
  commands exists; `scripts/run_all.sh` regenerates `docs/results.md`, the TSVs and every figure
  with no diff (`covers.png` now gitignored); links in the post, README, `docs/results.md`,
  `docs/known_issues.md` and `results/README.md` resolve (the post's only repo link is
  `#reproduce`, still a heading).
- **Archive:** state files, `docs/reviews/`, `docs/cover.md`, this journal, `docs/trim.md` and E12
  moved to `archive/research-post/` (`INDEX.md`). phase_check reads `archive/research-post/phase.md`.
