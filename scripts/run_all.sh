#!/usr/bin/env bash
# Rebuild every table and figure from the run outputs in results/raw/ (CPU, about a minute).
#   bash scripts/run_all.sh
# The runs themselves (SFT, GRPO, evals) need a TPU v6e-8: see README "Reproduce" and scripts/vm/.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python analysis/summary.py results/raw/v6e8-2026-12-18 results/raw/gemini-2026-12-18
uv run python analysis/plots.py
uv run python analysis/cover.py
