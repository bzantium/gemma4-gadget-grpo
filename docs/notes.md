# Notes

## Parked threads

### Train/rollout layout on one v6e-8 (mesh A/B)

- **Seen so far:** c1 fsdp1,tp8 shared weights: train 30.1 s/step, HW FLOP util about 2.5%,
  collectives about 40% of device time; c5 rollout 4 + train 4 with off_policy 1: rollout hidden
  but sync 15-19 s through the host; c6 packing 16384: train 12.6-21 s (TPU logprob match not
  checked; check failed on a splash block-size error, fixed in probe commit 0db40fa, not rerun);
  c2 fsdp8 OOM at train compile (123 GB temporaries), c3 fsdp4,tp2 stopped. Source: probe
  `docs/next_slice_mesh_ab.md`, `gs://.../runs/ab/`, `runs/ab2/`.
- **Next experiment:** packing logprob check on TPU, then fsdp4,tp2 with micro-batching.
- **Why parked:** a systems question; the post is about what the policy learned.
- **Own post?** Possibly, for readers running Tunix RL on a MoE at 8 chips, if the packing and
  fsdp runs complete.

### grpo2's higher C

- **Seen so far:** grpo2 (harder A/B/D goals) reached C 30.3/25.0/20.8 at steps 30/50/60 while
  seeds stayed 70-76 and D3 fell. Logged only; not used for selection.
- **Next experiment:** none in this post; would need a held-out C split for selection.
- **Why parked:** chasing C after seeing it breaks the pick rule.
- **Own post?** No.
