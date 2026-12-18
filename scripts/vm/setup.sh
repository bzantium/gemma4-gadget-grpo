#!/usr/bin/env bash
# Idempotent setup of a fresh single-host TPU v6e-8 VM (runtime v2-alpha-tpuv6e) for the 26B-A4B
# GRPO + LoRA smoke test (scripts/vm26b_smoke.sh). Safe to rerun: finished parts are skipped.
#
# Copy first (from your machine, see README in the report):
#   ~/gadget/probe/                      this repo (with sim_server.py, gadget/, rl/, scripts/)
#   ~/gadget/tunix-gadget-26b.tar.gz     git archive of the Tunix branch gadget-26b
# Gemma is gated on Hugging Face: run `hf auth login` (or export HF_TOKEN) on the VM before this.
# Run:
#   nohup setsid bash ~/gadget/probe/scripts/vm/setup.sh > ~/gadget/setup.log 2>&1 &
#
# Layout: ~/gadget/{venv_tunix,venv_k,Kinetix,tunix,runs}; weights in $HF_HUB_CACHE (default ~/gadget/hf).
set -euo pipefail
G=${G:-$HOME/gadget}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
mkdir -p "$G/runs"
cd "$G"
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ -z "${HF_HUB_CACHE:-}" ]; then
  # Not /dev/shm: systemd-logind (RemoveIPC=yes) wipes a user's /dev/shm files when their last SSH
  # session ends, which took the 49 GB checkpoint with it on the first VM.
  HF_HUB_CACHE=$G/hf
fi
export HF_HUB_CACHE HF_XET_HIGH_PERFORMANCE=1
mkdir -p "$HF_HUB_CACHE"
echo "HF_HUB_CACHE=$HF_HUB_CACHE" > "$G/env.sh"
log "HF_HUB_CACHE=$HF_HUB_CACHE"

export UV_SYSTEM_PYTHON=false UV_CACHE_DIR=$G/.uv-cache UV_PYTHON_PREFERENCE=only-managed
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=$HOME/.local/bin:$PATH
fi

# 1. Weights (background; the longest part). The vision tower is skipped by the text-only loader
#    but is in the same shards, so the whole checkpoint is fetched.
if [ ! -f "$G/.model_done" ]; then
  log "downloading $MODEL"
  (
    [ -x "$G/venv_dl/bin/python" ] || { uv venv -q -p 3.12 "$G/venv_dl" && uv pip install -q --python "$G/venv_dl/bin/python" "huggingface_hub[hf_xet]"; }
    "$G/venv_dl/bin/python" - "$MODEL" <<'EOF'
import sys, huggingface_hub as h
p = h.snapshot_download(sys.argv[1], max_workers=16, ignore_patterns=["*.gguf"])
print("model at", p)
EOF
    touch "$G/.model_done"
  ) > "$G/runs/model_download.log" 2>&1 &
  MPID=$!
else
  MPID=
fi

# 2. Kinetix venv (simulator, CPU JAX 0.9.0 as the local .venv: kinetix-env 3.0.2, jax2d 1.0.1).
if [ ! -f "$G/.kinetix_done" ]; then
  log "kinetix venv"
  [ -x "$G/venv_k/bin/python" ] || uv venv -q -p 3.12 "$G/venv_k"
  [ -d "$G/Kinetix" ] || git clone -q https://github.com/FLAIROx/Kinetix.git "$G/Kinetix"
  git -C "$G/Kinetix" checkout -q 80ee9c292837c825cafaf9889323fdcc212efd1b
  uv pip install -q --python "$G/venv_k/bin/python" "jax==0.9.0" "jaxlib==0.9.0" "jax2d==1.0.1" "jaxgl==1.0.1" \
    "flax==0.12.6" pillow -e "$G/Kinetix"
  touch "$G/.kinetix_done"
fi

# 3. Tunix venv: pinned stack of the CPU test + jax[tpu] + tokamax, then the patched Tunix.
TARBALL=$G/tunix-gadget-26b.tar.gz
if [ ! -f "$G/.tunix_deps_done" ]; then
  log "tunix venv"
  [ -x "$G/venv_tunix/bin/python" ] || uv venv -q -p 3.12 "$G/venv_tunix"
  uv pip install -q --python "$G/venv_tunix/bin/python" -r "$G/probe/rl/requirements-tunix.txt" \
    "jax[tpu]==0.11.2" "jaxlib==0.11.2" "tokamax==0.0.17"
  touch "$G/.tunix_deps_done"
fi
# Reinstall Tunix whenever the tarball changes (new patches).
SUM=$(sha256sum "$TARBALL" | cut -c1-16)
if [ "$(cat "$G/.tunix_sum" 2>/dev/null)" != "$SUM" ]; then
  log "installing patched tunix ($SUM)"
  rm -rf "$G/tunix" && mkdir -p "$G/tunix" && tar -xzf "$TARBALL" -C "$G/tunix"
  uv pip install -q --python "$G/venv_tunix/bin/python" --no-deps --reinstall "$G/tunix"
  echo "$SUM" > "$G/.tunix_sum"
fi

# 4. Checks: Tunix sees 8 chips; the simulator scores the reference designs (rl/test_sim_client.py).
"$G/venv_tunix/bin/python" -c "import jax, tunix, qwix, flax; print('jax', jax.__version__, 'flax', flax.__version__, 'devices', len(jax.devices()), jax.devices()[0].device_kind)"
(cd "$G/probe" && "$G/venv_tunix/bin/python" rl/test_sim_client.py --sim_python "$G/venv_k/bin/python") | tail -3
"$G/venv_k/bin/python" -c "import importlib.metadata as m; print({k: m.version(k) for k in ['jax','jaxlib','kinetix-env','jax2d']})"
if [ -n "$MPID" ]; then log "waiting for the model download"; wait "$MPID"; fi
tail -1 "$G/runs/model_download.log"
du -sh "$HF_HUB_CACHE" 2>/dev/null | tail -1
log SETUP_DONE
