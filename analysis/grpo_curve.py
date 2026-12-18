"""Reward curve of a GRPO run from episodes.jsonl, in blocks of steps (train goals: diagnostic only).

  python analysis/grpo_curve.py runs/vm/grpo1/episodes.jsonl [--block 10] [--relabel_from 100 --relabel_by 50]
--relabel_*: grpo1's records after the step-50 resume carry step + 50 (fixed in train_gadget since);
labels >= relabel_from are shifted down by relabel_by.
"""
import argparse, collections, json
p = argparse.ArgumentParser(); p.add_argument("path"); p.add_argument("--block", type=int, default=10)
p.add_argument("--relabel_from", type=int, default=0); p.add_argument("--relabel_by", type=int, default=0)
a = p.parse_args()
by = collections.defaultdict(list)
for l in open(a.path):
  e = json.loads(l); s = e["step"]
  if a.relabel_by and s >= a.relabel_from: s -= a.relabel_by
  by[s // a.block].append(e)
for b in sorted(by):
  es = by[b]; n = len(es)
  print(f"steps {b*a.block}-{b*a.block+a.block-1}: episodes {n} reward {sum(e['reward'] for e in es)/n:.3f} "
        f"success {sum(e['success'] for e in es)/n:.3f} success_turn1 {sum(e['turns'][0]['success'] for e in es)/n:.3f}")
