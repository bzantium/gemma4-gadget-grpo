#!/usr/bin/env bash
G=$HOME/gadget; source $G/env.sh; export HF_HUB_CACHE HF_HUB_OFFLINE=1 JAX_COMPILATION_CACHE_DIR=$G/.jax_cache
RUN=$G/runs/${1:-sft1}; mkdir -p $RUN; cd $G/probe
$G/venv_tunix/bin/python rl/sft_gadget.py --out_dir $RUN \
  --ckpt_dir gs://$GCS_BUCKET/ckpt/${1:-sft1} --save_every 40 "${@:2}" > $RUN/stdout.log 2>&1
echo "exit $?" >> $RUN/stdout.log
gcloud storage rsync -r $RUN gs://$GCS_BUCKET/runs/${1:-sft1} >/dev/null 2>&1
