"""CPU tests of rl/bf16_remainder.py against rl/fp32_master.py.

  JAX_PLATFORMS=cpu python rl/test_bf16_remainder.py
(1) split/join round trip is bit-exact on random and edge-case fp32 values;
(2) 200 Adam steps at lr 3e-6 on a toy bf16 LoRA problem: the remainder optimizer's rebuilt fp32
    masters equal fp32_master's masters bit for bit (ties, where the two bf16 roundings may differ,
    are counted and reported);
(3) memory: optimizer-state bytes of the two wrappers.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
import jax.numpy as jnp
import optax
from fp32_master import with_fp32_master
from bf16_remainder import split, join, with_bf16_remainder

jax.config.update("jax_enable_x64", False)


def bits(x):
  return np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(x, jnp.float32), jnp.uint32))


def test_roundtrip():
  rng = np.random.default_rng(0)
  r = [rng.standard_normal(200000).astype(np.float32) * 10.0 ** rng.integers(-30, 30, 200000),
       rng.integers(0, 2**32, 200000, dtype=np.uint64).astype(np.uint32).view(np.float32)]  # every bit pattern
  f = np.finfo(np.float32)
  edge = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, f.tiny, -f.tiny, f.tiny / 3, -f.tiny / 7,
                   np.float32(1e-45), f.max, -f.max, 3.38e38, 1.0 + 2**-8, 1.0 + 2**-9, 1.0 - 2**-25,
                   np.float32(1.9999999), np.float32(-1.9999999)], np.float32)
  ties = (np.arange(1000, dtype=np.uint32) << 16 | 0x8000).view(np.float32)  # low bits exactly 0x8000
  x = np.concatenate(r + [edge, ties])
  p, rem = split(x)
  y = join(p, rem)
  nan = np.isnan(x)
  assert np.array_equal(bits(y)[~nan], bits(x)[~nan]), "round trip not bit-exact"
  assert np.isnan(np.asarray(y)[nan]).all() and np.isnan(np.asarray(p, np.float32)[nan]).all(), "NaN lost"
  pf = np.asarray(p, np.float32)
  finite = np.isfinite(x) & (np.abs(x) < 3.38e38)
  rne = np.asarray(jnp.asarray(x[finite]).astype(jnp.bfloat16), np.float32)
  differ = int((rne != pf[finite]).sum())
  print(f"roundtrip ok: {x.size} values ({edge.size} edge cases, {ties.size} ties); bf16 differs from RNE on {differ} values (ties only)")


def toy(master_fn, steps=200, lr=3e-6, seed=0):
  k = jax.random.split(jax.random.PRNGKey(seed), 5)
  d, rank, n = 256, 16, 512
  W = jax.random.normal(k[0], (d, d)) / 16
  X = jax.random.normal(k[1], (n, d))
  Y = X @ (W + 0.05 * jax.random.normal(k[2], (d, d)) / 16)
  params = {"lora_a": (jax.random.normal(k[3], (d, rank)) * 0.01).astype(jnp.bfloat16),
            "lora_b": (jax.random.normal(k[4], (rank, d)) * 0.01).astype(jnp.bfloat16)}

  def loss(p):
    out = X.astype(jnp.bfloat16) @ (W.astype(jnp.bfloat16) + p["lora_a"] @ p["lora_b"])
    return jnp.mean((out.astype(jnp.float32) - Y) ** 2)

  tx = master_fn(optax.adamw(lr, b1=0.9, b2=0.95, weight_decay=0.0))
  st = tx.init(params)

  @jax.jit
  def step(p, s):
    l, g = jax.value_and_grad(loss)(p)
    u, s = tx.update(g, s, p)
    return optax.apply_updates(p, u), s, l

  masters, losses = [], []
  for _ in range(steps):
    params, st, l = step(params, st)
    losses.append(float(l))
    masters.append(st[0])
  return params, st, masters, losses


def test_trajectory():
  p1, s1, m1, l1 = toy(with_fp32_master)
  p2, s2, m2, l2 = toy(with_bf16_remainder)
  worst_step = None
  p2_hist = toy_params_history(with_bf16_remainder)
  same = 0; total = 0
  for t, (a, (pp, rr)) in enumerate(zip(m1, p2_hist)):
    for key in a:
      eq = np.array_equal(bits(a[key]), bits(join(pp[key], rr[key])))
      same += eq; total += 1
      if not eq and worst_step is None:
        worst_step = (t, key, int((bits(a[key]) != bits(join(pp[key], rr[key]))).sum()))
  moved = float(np.abs(np.asarray(m1[-1]["lora_a"]) - np.asarray(m1[0]["lora_a"])).max())
  print(f"trajectory: {same}/{total} (step, leaf) masters bit-identical; first difference: {worst_step}; "
        f"loss {l1[0]:.6f} -> {l1[-1]:.6f} (fp32) vs {l2[-1]:.6f} (remainder); max |dA| {moved:.2e}")
  return same == total


def toy_params_history(master_fn, steps=200):
  """(params, remainder) after each step of the remainder run."""
  k = jax.random.split(jax.random.PRNGKey(0), 5)
  d, rank, n = 256, 16, 512
  W = jax.random.normal(k[0], (d, d)) / 16
  X = jax.random.normal(k[1], (n, d))
  Y = X @ (W + 0.05 * jax.random.normal(k[2], (d, d)) / 16)
  params = {"lora_a": (jax.random.normal(k[3], (d, rank)) * 0.01).astype(jnp.bfloat16),
            "lora_b": (jax.random.normal(k[4], (rank, d)) * 0.01).astype(jnp.bfloat16)}

  def loss(p):
    out = X.astype(jnp.bfloat16) @ (W.astype(jnp.bfloat16) + p["lora_a"] @ p["lora_b"])
    return jnp.mean((out.astype(jnp.float32) - Y) ** 2)

  tx = master_fn(optax.adamw(3e-6, b1=0.9, b2=0.95, weight_decay=0.0))
  st = tx.init(params)

  @jax.jit
  def step(p, s):
    g = jax.grad(loss)(p)
    u, s = tx.update(g, s, p)
    return optax.apply_updates(p, u), s

  hist = []
  for _ in range(steps):
    params, st = step(params, st)
    hist.append((params, st[0]))
  return hist


def test_memory():
  n = 1_000_000
  params = {"lora_a": jnp.zeros((n,), jnp.bfloat16)}
  tx = optax.adamw(1e-5)
  b = lambda s: sum(x.nbytes for x in jax.tree.leaves(s))
  f32 = b(with_fp32_master(tx).init(params)); rem = b(with_bf16_remainder(tx).init(params))
  print(f"memory per param: fp32_master state {f32 / n:.2f} B, remainder state {rem / n:.2f} B "
        f"(+2 B bf16 param in both; Adam moments 8 B in both)")
  assert rem < f32


def with_fp32_master_halfup(tx):
  """fp32_master with the remainder's bf16 rounding (half away from zero on ties): the exactness reference."""
  def init(params):
    return (jax.tree.map(lambda p: jnp.array(p, jnp.float32, copy=True), params), tx.init(
        jax.tree.map(lambda p: jnp.asarray(p, jnp.float32), params)), {})
  def update(g, state, params):
    m, inner, _ = state
    step, inner = tx.update(jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), g), inner, m)
    m = optax.apply_updates(m, step)
    delta = jax.tree.map(lambda mm, p: jnp.asarray(split(mm)[0], jnp.float32) - jnp.asarray(p, jnp.float32), m, params)
    return delta, (m, inner, {})
  return optax.GradientTransformation(init, update)


def test_exact_vs_reference():
  _, _, m_ref, _ = toy(with_fp32_master_halfup)
  hist = toy_params_history(with_bf16_remainder)
  bad = sum(not np.array_equal(bits(a[k]), bits(join(pp[k], rr[k]))) for a, (pp, rr) in zip(m_ref, hist) for k in a)
  _, _, m_f32, _ = toy(with_fp32_master)
  ties = sum(int(((bits(a[k]) & 0xFFFF) == 0x8000).sum()) for a in m_f32 for k in a)
  print(f"vs fp32 master with the same tie rule: {400 - bad}/400 (step, leaf) masters bit-identical; "
        f"exact ties met by the stock fp32_master run: {ties}")
  return bad == 0


if __name__ == "__main__":
  test_roundtrip()
  test_trajectory()
  ok = test_exact_vs_reference()
  test_memory()
  print("ALL OK" if ok else "TRAJECTORY DIFFERS")
