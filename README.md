# Gemma 4 26B-A4B learns physics gadgets with GRPO, on one Cloud TPU v6e-8

Gemma 4 26B-A4B writes 2D physics gadgets as JSON, the Kinetix simulator runs them, and the
model gets one more try after seeing what happened. SFT and then GRPO with Tunix on one TPU v6e-8
lifted success on new tasks from the gadget families it practiced from 10% to 74%, and on a new
family only from 11% to 18%. The story is in
[the blog post](https://bzantium.github.io/posts/gemma4-gadget-grpo/). This repo holds the task,
the training and evaluation code, every run's raw output, and the scripts that turn them into the
post's numbers; it is not a library.

## Results at a glance

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/journey-dark.png"><img alt="Held-out success in two turns: near tasks go from 10% (base) to 36% (SFT) to 74% (GRPO step 50); the new family C goes from 11% to 6% to 18%. Gemini Flash's first try: 29% and 62%." src="docs/figures/journey.png"></picture>

Success in two tries on the held-out tasks, 8 samples per goal, Gemma 4 26B-A4B on one TPU v6e-8.
Near tasks: all variants of A5, B4 and D3 (27 goals, 216 episodes); new family: all of family C
(45 goals, 360 episodes).

| model | near tasks, 2 tries | near tasks, 1st try | family C, 2 tries | family C, 1st try |
|---|---:|---:|---:|---:|
| Gemma base | 10.2 | 6.9 | 11.4 | 4.2 |
| Gemma SFT | 36.1 | 24.5 | 6.1 | 3.1 |
| Gemma GRPO step 50 (picked) | **74.1** | **52.8** | 18.1 | 7.2 |
| Gemini 3.8 Flash (thinking low) | - | 28.7 | - | **62.2** |

Each episode is simulated with the same Kinetix grader; the checkpoint was picked on the near tasks
only, by a rule written before the later checkpoints were evaluated. Standard errors, per-task
numbers, the other checkpoints and the controls are in [docs/results.md](docs/results.md).

## Reproduce

**Tables and figures from the run outputs** (any machine, CPU, about a minute):

```bash
git clone https://github.com/bzantium/gemma4-gadget-grpo && cd gemma4-gadget-grpo
uv sync                    # https://docs.astral.sh/uv/
bash scripts/run_all.sh    # results/*.tsv, the AUTO tables in docs/results.md, docs/figures/
uv run pytest              # the analysis pipeline on synthetic episodes
```

**The runs** need one Cloud TPU v6e-8 VM (runtime `v2-alpha-tpuv6e`), about 9 hours for SFT,
GRPO to step 100 and the evals, access to `google/gemma-4-26B-A4B-it` on Hugging Face, and a GCS
bucket for checkpoints. The scripts in `scripts/vm/` are the ones that ran, so some carry one-off
waits and names from that session (listed in [docs/known_issues.md](docs/known_issues.md)); they
expect this repo at `~/gadget/probe` on the VM. Build the Tunix tarball that `setup.sh` installs
from upstream Tunix and the six patches:

```bash
git clone https://github.com/google/tunix && cd tunix && git checkout 2134a9176
git -c user.name=gadget -c user.email=gadget@localhost am ~/gadget/probe/patches/tunix/*.patch
git archive -o ~/gadget/tunix-gadget-26b.tar.gz HEAD && cd ..
```

Then:

```bash
export GCS_BUCKET=<your bucket>
bash ~/gadget/probe/scripts/vm/setup.sh       # Tunix tarball, Kinetix, weights
STEPS=100 bash ~/gadget/probe/scripts/vm/grpo.sh   # SFT (data/sft_v2.jsonl), its held-out eval, GRPO
bash ~/gadget/probe/scripts/vm/eval.sh eval_base_heldout
bash ~/gadget/probe/scripts/vm/eval.sh eval_grpo1s50_heldout ~/gadget/runs/grpo1/lora_step50
SKIP_PREP=1 DEADLINE=<UTC hh:mm> bash ~/gadget/probe/scripts/vm/grpo2.sh  # GRPO-2 on data/goals_v3.jsonl
```

`SKIP_PREP=1` skips `grpo2.sh`'s first part, which waited for the session's own stop script and
rebuilt `data/goals_v3.jsonl` from a probe run; the committed file is the one that was used.
GRPO-2 trains to step 30, evaluates, and goes on only if the near-task score is at least
`SEED_BAR` (68); it then runs until `DEADLINE`, a UTC clock time today (default 08:30), and stops
at the next checkpoint (every 10 steps). Steps 31-60 took about 35 minutes of training plus
checkpoint saves, so set `DEADLINE` about 45 minutes after the step-30 eval to stop near step 60.
GRPO-2's held-out evals at steps 50 and 60 came from `scripts/vm/ckpt_eval.sh`.

Each run writes `episodes.jsonl`, `steps.jsonl` and `events.jsonl`; copy them under
`results/raw/<tag>/` and rerun `scripts/run_all.sh`.

**The Gemini Flash baseline** (Vertex AI, about USD 7 for the 576 answers; set `VERTEX_PROJECT`):

```bash
uv run --with google-genai python gemini/gemini_gen.py --model gemini-3.8-flash --goals data/goals_v2.jsonl \
  --splits heldout_family,heldout_seed --n 8 --thinking low --out results/raw/<tag>/flash_turn1.jsonl
# scoring needs Kinetix: run it in the VM's simulator venv (~/gadget/venv_k)
JAX_PLATFORMS=cpu python gemini/score_turn1.py results/raw/<tag>/flash_turn1.jsonl data/goals_v2.jsonl \
  results/raw/<tag>/flash_turn1.scored.jsonl
```

## What's here

Where each part of [the post](https://bzantium.github.io/posts/gemma4-gadget-grpo/) comes from.
Tables are the AUTO blocks in [docs/results.md](docs/results.md) (`analysis/summary.py`), figures
are `analysis/plots.py`; raw paths are under `results/raw/`.

| post section | code and run script | raw output -> table or figure |
|---|---|---|
| A gadget is a JSON file, a goal is a touch | `gadget/tasks.py`, `prompt.py`, `reward.py`; `builders/make_goals.py`; `gemini/gemini_gen.py`, `score_turn1.py` | `data/goals_v2.jsonl`; `v6e8-2026-12-18/eval_base_heldout/`, `gemini-2026-12-18/flash_turn1.scored.jsonl` -> held-out table; loop figure |
| Copying the teacher did not reach the new family | `builders/build_sft.py`, `search.py`; `rl/sft_gadget.py` via `scripts/vm/grpo.sh` (`sft.sh`) | `data/sft_v2.jsonl`; `eval_sft2_heldout/`, `eval_sft2s50_heldout/`, `eval_sft2s100_heldout/`, `sft2r/` -> held-out, format or physics, second look, coverage |
| Fifty steps from 36% to 74% | `rl/train_gadget.py` via `scripts/vm/grpo.sh`, `scripts/vm/eval.sh` | `grpo1/`, `eval_grpo1s50_heldout/` -> held-out, per task, format or physics, goals reached; journey figure |
| The training set ran out of signal | `builders/make_hard_goals.py`, `build_goals_v3.py`; `scripts/vm/grpo2.sh`, `ckpt_eval.sh` | `data/goals_v3.jsonl`; `grpo1/`, `grpo2/`, `eval_grpo1s100_heldout/`, `eval_grpo2s{30,50,60}_heldout/` -> training signal, signal left; signal figure |
| A new family, and what a second look is worth | the same evals; `analysis/geometry_dump.py`, `scene.py` | the eval `episodes.jsonl` -> per task, second look, goals reached; `render/picked_dense.json` -> rollouts figure; per-task figure |
| Eight simulators on one host | `sim_server.py`, `rl/sim_client.py`, `rl/test_sim_parallel.py` | `grpo1/steps.jsonl`, `grpo2/steps.jsonl`, each eval's `events.jsonl`, `eval_grpo1s100_fast/` -> "Systems notes" |
| No held-out task in any training data | `results/probe/leakage.py` | `results/probe/leakage.txt` |
| Cover | `scripts/cover_pilot.py` (Gemini image; prompt in `archive/research-post/cover.md`); code-drawn alternates from `analysis/cover.py` | `docs/figures/cover_candidate_{a,b,c}.png` |

## Layout

```
gadget/        tasks, prompt, JSON-to-Kinetix loader, reward and feedback text
sim_server.py  the simulator process (CPU JAX); rl/sim_client.py talks to one or more (8 for GRPO-2)
rl/            Tunix SFT and GRPO drivers (train_gadget.py), their tests
builders/      goal variants, SFT data (Flash answers and simulator search), harder goals
data/          goals_v2 (train and held-out), goals_v3 (harder train goals), sft_v2
patches/tunix/ the six patches on google/tunix 2134a9176
results/raw/   every run's output, with PROVENANCE.md
analysis/      tables (summary.py), figures (plots.py), cover, geometry for the frame figures
docs/          results.md (tables), known_issues.md, figures/
archive/       research-post/: the working notes and review records behind the post (INDEX.md)
```

## Known issues

See [docs/known_issues.md](docs/known_issues.md).

## Acknowledgments

Built on [Tunix](https://github.com/google/tunix) and [Kinetix](https://github.com/FLAIROx/Kinetix)
(with its physics engine jax2d). The TPU time came from Google Cloud credits.

## References

- [The blog post](https://bzantium.github.io/posts/gemma4-gadget-grpo/)
- [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) (Gemma terms of use; weights not in this repo)
- [Kinetix](https://arxiv.org/abs/2410.23208) (Matthews et al., ICLR 2025)
- [GRPO](https://arxiv.org/abs/2402.03300) and [DAPO](https://arxiv.org/abs/2503.14476)
- `data/sft_v2.jsonl` includes 721 answers generated by Gemini 3.8 Flash, subject to the Gemini API terms.

## License

MIT, except `patches/tunix/`, which modify google/tunix and are under its Apache-2.0 license.
