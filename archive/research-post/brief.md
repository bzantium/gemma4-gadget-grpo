# Brief

- **Topic:** Gemma 4 26B-A4B (MoE) learns to design 2D physics gadgets in Kinetix (turn 1: a design
  as JSON; turn 2: a fix after seeing what the simulation did), with SFT then GRPO through Tunix on
  one Cloud TPU v6e-8. Experiments are done; this run writes the post and the repo from them.
- **Environment:** done on v6e-8 flex-start VMs (europe-west4-a), Tunix with local patches
  (probe `patches/tunix/` 0001-0006, 0007 in probe commit 2ef7c2d), Kinetix simulator on the VM's CPUs (8 sim servers), Gemini API for
  SFT data and a baseline. Local WSL (CPU only) for analysis. No TPU, Colab or GCS writes in this
  phase; GCS read-only.
- **Reader:** an ML engineer who has fine-tuned an LLM with LoRA and has heard of GRPO, wants to
  RL-train an open model on a task with an automatic checker (a simulator, tests, a game), and is
  new to Tunix, TPUs and Kinetix.
- **Promise:** RL against a simulator on one TPU v6e-8 made Gemma 4 26B far better at the kinds of
  gadgets it practiced (10% to 74% on new tasks from those families, past Gemini Flash's first
  try) and only a little better at a new kind (11% to 18% at the checkpoint picked on the practiced
  families, 21-30% after more training on harder goals, against Flash's 62% on its first try).
  (Gemma's numbers are two tries with feedback; first try to first try: seeds 53% vs 29%, C 7% vs
  62%. Revised again after E2.)
  (Revised after plan review P1-1, P1-2: the old wording "not a better physicist" held only for the
  picked checkpoint, and the second-turn finding moves from the promise to the body.)
- **Motivation (owner, 2026-12-18):** RLVR for LLMs has mostly been text in, text out: the model
  writes an answer and a string match or a unit test grades it. The owner wanted to see whether the
  same recipe holds when the grader is a physics engine: the model still writes text (a JSON
  gadget), but the reward comes from running it in Kinetix. Hook (owner chose to combine): "A
  language model can tell you why a ball rolls down a ramp. Can it build the ramp?" Kinetix is
  normally a benchmark for RL agents that act in the scene; here the simulator is only the grader.
  The ending answers both: the recipe works on practiced families, and the known RLVR limits
  (saturated prompts carry no signal, little transfer to new families) show up here too.
- **Main question:** When RL against a simulator lifts held-out success from 10% to 74%, what did
  the model actually learn?
- **Prior work:**
  - Kinetix (Matthews et al., ICLR 2025, https://arxiv.org/abs/2410.23208): the 2D physics
    simulator and its open-ended tasks, trained with RL agents that act per step, not LLMs that
    write a whole design.
  - GRPO (DeepSeekMath, https://arxiv.org/abs/2402.03300) and DAPO's dynamic sampling
    (https://arxiv.org/abs/2503.14476): the algorithm and the trick used against zero-advantage
    groups.
  - "SFT Memorizes, RL Generalizes" (Chu et al. 2025, https://arxiv.org/abs/2501.17161): RL
    transfers to rule and visual variants where SFT does not. Here SFT narrowed the model too, and
    RL transferred well to new tasks of the same families and partly to a new family.
  - "Does RL Really Incentivize Reasoning Capacity...?" (Yue et al. 2025,
    https://arxiv.org/abs/2504.13837): RL mostly sharpens sampling toward answers the base already
    reaches at larger k. The pass@k table here asks the same of GRPO (seeds: yes; new family: no)
    and of the second turn.
  - Tunix (https://github.com/google/tunix) and the owner's "Poor Man's Agentic RL" post
    (/posts/agentic-rl-v5e/): Tunix GRPO on Gemma 4 E-size models, a game reward, one v5e chip; that
    post is the systems journey. This one is about what the policy learned, on a 26B MoE.
  - URLs to recheck in Phase 3.
- **What this post adds:** an LLM writing whole physics designs for a real simulator, trained end
  to end on one v6e-8 for about USD 200, with held-out tasks at two distances (new tasks in trained
  families, a new family) and a strong-model baseline, and what that split says RL taught.
- **Probe results** (scripts and output in `results/probe/`, inputs in the probe folder
  `the probe working folder`):
  - All held-out numbers below recomputed from the eval episodes: `heldout_table.txt`.
  - Format vs physics (`validity.txt`): on held-out seeds, turn-1 success among designs that ran
    went 12.6% (base) to 53.0% (GRPO step 50), so the gain is not only valid JSON. On C at the pick
    it went 11.9% to 7.4%: that C gain came from validity (35% to 97.5% valid) and the second turn;
    at grpo2-30 it was 22.5%.
  - Second-turn control (`se_pass2.txt`, paired in `paired_passk.txt`): 2-turn success minus two
    independent first tries (turn-1 pass@2, from the 8 samples per goal), goal-clustered SE. At the
    pick: seeds +2.1 (SE 2.8), C +5.0 (SE 1.8). At SFT2 and grpo2-30/50 on seeds: -5.7 (3.6), -5.8
    (2.1), -5.2 (1.7). So the feedback turn is worth about one fresh try on the practiced families
    and adds about 5 points on the new family at the pick. This moved the second turn out of the
    promise.
  - Coverage (`paired_passk.txt`): on seeds, 2-turn pass@8 was already 96.3 at SFT2 (100 at
    GRPO-50), so GRPO mostly made the first sample right (pass@1 36.1 to 74.1); on C, pass@8 grew
    (37.8 SFT2, 57.8 GRPO-50, 73.3 grpo2-30).
  - Noise (`se_pass2.txt`): 2-turn SE by goal-clustered bootstrap 3.5 points (seeds, GRPO-50; 27
    goals x 8) and 3.0 (C; 45 goals x 8). The 27 seed goals are variants of only 3 tasks (A5, B4,
    D3; B4 is B1's text plus a red strip), so this SE is within-task noise and a lower bound;
    per-task swings between checkpoints reach 30-50 points (D3 65.3 to 18.1 at step 100).
  - Leakage (`leakage.txt`): SFT pairs (1,688) and GRPO train goals (goals_v2, goals_v3) come only
    from train seeds; 0 from A5/B4/D3 or C.
  - Overfitting (`zero_adv.txt`, `train_curves.txt`): zero-advantage groups 10% to 89-90% (grpo1),
    24% to 71-72% (grpo2); train-goal success 97% by steps 50-59.
  - Gemini 3.8 Flash baseline (`gemini_flash_heldout_turn1.json`, `_meta.txt`): one try, thinking
    low, same 576 held-out prompts x 8: seeds 28.7%, C 62.2%; USD 7.10.
- **Narrative style:** investigation (1) as the spine, with one optimization-journey (2) section
  for base, SFT and GRPO, because the material is a big number (74%) and the question of what it
  means, answered by experiments that rule things out (format, a second sample, the C family, more
  steps); the dead ends (SFT narrowing, step 100, grpo2) are real and in the order they happened.
- **Flow:** T2, And, But, Therefore, because each stage was a decision forced by the previous
  result (SFT helped but narrowed C, so GRPO; GRPO saturated, so harder goals; harder goals hurt
  D3, so the preset pick rule). The last three posts used T3 (rain maps), a result-first T4
  (landslides) and a journey (int4 kernel); T2 is not the flow all three used.
- **Summary form:** S2, key takeaways, because the reader leaves with transferable lessons about
  RL on a simulator task (where it transfers, how to read a second turn, when to stop), not flags
  to copy. The last three used S5, S3, S6.
- **Hypotheses** (each mapped to existing results; plan.md E-ids):
  - H1: SFT on teacher answers and search wins raises held-out-seed success but not new-family
    success (false if C rises as much as seeds). Seeds 10.2 to 36.1, C 11.4 to 6.1: holds for
    "not on C", but the C drop is -5.3 with task-clustered SE 3.7 (from C2 and C4), turn 1 barely
    moved (-1.1), and most of it is the lost second-turn benefit. Read: SFT did not help C (E2-3).
  - H2: GRPO from SFT lifts held-out-seed 2-turn success by more than 20 points within 50 steps
    (false if under 20 or within 2 SE). 36.1 to 74.1: holds (one RL seed).
  - H3: the GRPO gain on held-out seeds is physics, not format (false if turn-1 success among
    valid designs does not rise). 32.7 (SFT2) to 53.0: holds on seeds. On C it depends on the
    checkpoint: 11.9 base, 4.5 SFT2, 7.4 at the pick, 22.5 at grpo2-30.
  - H4: training past saturation hurts held-out success (false if step 100 and grpo2-60 are within
    1 SE of step 50 on every seed task). Step 100: 62.5 vs 74.1, driven by D3 (65.3 to 18.1) while
    B4 rose to 98.6; grpo2-60 69.9, D3 16.7. Holds per task, weak in aggregate (seed SE 7.5 at
    step 100).
  - H5: the second turn uses the simulator's feedback (false if 2-turn success minus turn-1 pass@2
    is within 2 paired SE of zero). Seeds at the pick: +2.1 (SE 2.8), false; at SFT2 and grpo2
    steps 30 and 50 the second turn is below a fresh try (grpo2-60 +2.7, SE 2.2). On C the second
    turn beats a fresh try by 3-5 points at base (+3.5, SE 1.6) and after GRPO (pick +5.0, SE 1.8;
    step 100 +2.9), not after SFT (-2.2 to +0.2). RL restored a benefit SFT had removed (E2-2).
  - H6: after RL, Gemma's first try beats Gemini Flash's on held-out seeds but not on the new
    family (false if Gemma's turn 1 is below Flash on seeds, or above it on C at any checkpoint).
    Seeds 52.8 vs 28.7; C 7.2 at the pick, 17.5 at its best (grpo2-30), vs 62.2: holds. Flash
    thinks (about 2,800 thinking tokens), Gemma does not.
  - H8: on the practiced families GRPO sharpened what SFT could already reach; on the new family
    it widened what the model can reach (false if seed pass@8 rises by more than 2 SE, or C pass@8
    does not). Seeds 2-turn pass@8 96.3 to 100; C 37.8 to 57.8 (73.3 at grpo2-30). Revised (E2-1):
    with pass@1 this low, pass@8 cannot tell sharpening from widening. Against all 32 pre-RL
    samples per goal (33 of 45 C goals solved), the pick solves 26 C goals with 1 new; grpo2-30
    solves 33 with 4 new. Read: RL mostly sampled known solutions more often, also on C.
  - H7 (repo, systems): 8 parallel sim servers cut a warm GRPO step from 66-76 s to 46-62 s with
    the same rewards (0 mismatches on 256 answers).
- **Structure:**

  | part | section (working heading) | job | words |
  |---|---|---|---:|
  | opening | (no heading) | hook: a model that writes a gadget as JSON and watches it fail; the motive; the setup in one paragraph; how the post runs | 300 |
  | summary | Key takeaways (S2) | 3-4 self-standing lessons | 120 |
  | and | A gadget is a JSON file, a goal is a touch | the task, the simulator as referee, two turns, the reward, the held-out split at two distances (A5/B4/D3 vs family C); base 10.2% and Flash 28.7/62.2 | 450 |
  | but | Copying the teacher did not reach the new family | SFT on Flash answers and search wins: seeds 10 to 36, C 11 to 6 (within noise at task level; the second-turn benefit vanished) | 350 |
  | therefore (core) | Fifty steps from 36% to 74% | GRPO setup in brief (LoRA incl. experts, 8x8 groups); held-out 74.1 (A5 93, B4 64, D3 65); valid 99.5%; success among valid designs 33 to 53; Gemma's first try passes Flash's on seeds | 700 |
  | but | The training set ran out of signal | zero-advantage 10 to 89%, train 97% solved; D3 collapsing at step 100 (65 to 18) while B4 rose; harder goals (grpo2) held seeds at 70-76 and D3 fell again; the pick rule (seeds only, earliest unless 3 points better), written after the first checkpoint's eval and before the rest | 380 |
  | investigation | A new family, and what a second look is worth | C 11.4 to 18.1 at the pick and 25-30 after grpo2, all far under Flash's 62.2 (at the pick C1, C2, C4 move and C3, C5 stay near 0; grpo2 lifts C3 to 7-18, C5 stays 0); GRPO mostly made known solutions more likely (1 new C goal against all pre-RL samples); the feedback turn in one paragraph: worth one fresh try on seeds, 3-5 points more on C at base and after RL, gone after SFT | 500 |
  | practical | Eight simulators on one host | one paragraph: the sim was the bottleneck (8 servers, step 66-76 to 46-62 s, eval 27 to 11-15 min); one line on layouts (tp=8 shared weights kept; fsdp8 OOM); the cost in one line only if the owner wants it (style.md leaves costs out) | 250 |
  | ending | lessons, what's left, code link, further reading | earned lessons; what's left (one RL seed, three held-out seed tasks, Gemma without thinking mode); repo link | 400 |

  About 3,600 words; the core is "Fifty steps" and the turn is "A new family".
- **One post or a series:** one post. The mesh and layout A/B is not a second post here (see Out
  of scope and notes.md).
- **Title candidates:** (owner to pick; added 2026-12-18 for the combined hook: "It Can Explain the Ramp. Can It Build One?", "Text RLVR, Physics Grader: Teaching Gemma 4 to Build Gadgets")
  1. (recommended, question) "What Did Gemma 4 Learn from a Physics Simulator?"
  2. (claim) "RL Made Gemma 4 a Gadget Specialist, Not Yet a Physicist"
  3. (finding) "From 10% to 74% on Gadgets It Practiced, and 18% on a New Kind"
  4. (claim) "Good at the Gadgets It Practiced: RL on Gemma 4 26B with Tunix"
  Subtitle for all: "Gemma 4 26B-A4B designs Kinetix physics gadgets in two turns, trained with SFT
  then GRPO in Tunix on one Cloud TPU v6e-8, and tested on tasks it never saw."
- **Cover idea:** the relation is "solves what it practiced, misses what it didn't". Drawn in code
  from real episodes (Kinetix frames from the probe's `gadget/render.py` and `dense_render.py`),
  concrete and detailed, no words. Candidates:
  - A (recommended): two real scenes side by side at full detail, from real episodes of the
    picked checkpoint (design text from the GCS trajectory logs, frames from the probe's renderer).
    Left: a held-out B4 vehicle (cart, two motor wheels, chassis) caught mid-drive with faint motion
    ghosts of earlier frames, its green box touching the blue wall. Right: a C3 scene, the green
    ball still on its high shelf, the model's added ramp or pusher lying beside it, ghosts showing
    it moved and missed. Same palette and floor line, so the eye compares the two outcomes.
  - B: one GRPO group of eight rollouts of one train goal as an 8-panel grid of near-identical
    successful trajectories (the zero-advantage group): the model solves it the same way eight
    times, which is why learning stopped.
  - C: a two-turn pair on one held-out goal: turn 1's gadget and its traced path ending short, turn
    2's different gadget and path, with the ghost of turn 1 faint behind it.
  Background and palette differ from the last two covers (rain maps, landslides).
- **Out of scope:**
  - The mesh and layout A/B (fsdp vs tp, disaggregated 4/4 rollout and train, sequence packing,
    MFU 2.5%, collectives 40%): one practical paragraph at most; details stay in the repo docs and
    notes.md's parked thread. Packing is not claimed in the post (logprob match checked on CPU only).
  - The Tunix patches as a story (they go in the repo with a table; upstream PRs are a separate
    decision for the owner).
  - The early Colab model survey (E2B, E4B, Gemini Pro on the 20 seed tasks), except one sentence
    if the motive needs it.
  - Full fine-tuning, expert-parallel training, thinking mode for Gemma, other RL algorithms.
  - Cost and VM logistics beyond one line (flex-start waits, disk full, a lost checkpoint): they
    feed the struggle only where they changed a decision.
- **Companion repo:** working name `gemma4-gadget-grpo` (local, this repo);
  post slug the same once approved.
- **Published:** not yet; **Announced:** not yet
- **Going public:** 2026-12-19, repo made public after a clean secret scan (owner approved); post scheduled 2026-12-31 09:00 KST (blog PR #120)

## Gate A

- **Approved:** 2026-12-18 (owner, via the coordinator), all recommendations accepted:
  1. Motivation: text RLVR with a physics grader, opened with the ramp hook (see Motivation).
  2. Promise as revised after plan review (specialist on practiced families, a little better on new
     ones); the second turn is a body finding, not part of the promise.
  3. Disclose in the post that the pick rule was written five minutes after grpo1-50's eval was
     seen, and that grpo2-30 (not picked) has the higher C score (30.3).
  4. E11 (RL seed 2, TPU) and E12 (Flash second turn, Gemini) approved.
  5. No total-cost line in the post.
  6. Repo and slug: `gemma4-gadget-grpo`.
  7. The Gemini-generated SFT data (1,688 pairs) may go in the public repo; recheck the terms before
     going public.
  8. Title: candidate 2, "RL Made Gemma 4 a Gadget Specialist, Not Yet a Physicist" (owner said
     "제목 2번"; read as Gate A list item 2, to confirm in the draft).
- **Cancelled (owner, 2026-12-18, after approval):** E11 (TPU requests deleted before any node, cost
  0) and E12 (stopped after 82 calls, USD 0.45). The draft states one RL seed, backed by GRPO-2's
  72-76% and the goal-clustered SE 3.5, and only Flash's first turn. No more compute.
- **Compute cap:** TPU: one v6e-8 flex-start slice, at most 2.5 h, cap USD 35 (Gemma project total
  stays under USD 250). Gemini: cap USD 6 for E12 (Gemini total stays under USD 70). Spot needs
  the owner. If no flex-start capacity within a day, E11 becomes a limitation sentence ("one RL
  seed").
