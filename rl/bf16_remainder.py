"""fp32 master weights stored as a bf16 param plus an int16 remainder (2 extra bytes per param, not 4).

An fp32 number's top 16 bits are a bf16 number. If the model's bf16 param `p` is the master `m`
rounded to bf16 (round half up in magnitude, on the bit pattern), then

    bits32(m) = (bits16(p) << 16) + r,   r in [-32768, 32767]

so a signed int16 `r` per element rebuilds `m` bit-exactly from the bf16 param the model already
holds. `with_bf16_remainder(tx)` has the interface of `fp32_master.with_fp32_master(tx)`: the inner
optimizer (Adam, its moments stay fp32) runs on the rebuilt fp32 master; the returned update moves
each bf16 param exactly onto its new bf16 value (the difference of two bf16 numbers, exact in fp32
for any two values within 2**16 of each other's exponent range used here), and the new remainder
is kept in the state.

Rounding: bf16 = (bits32 + 0x8000) >> 16 on the unsigned pattern (round half away from zero). It
differs from round-to-nearest-even only on exact ties (low 16 bits == 0x8000), where RNE would need
r = +32768, one past int16. Carries into the exponent are handled by the integer add (1.99.. -> 2.0);
NaN stays NaN; +-inf and +-0 have r = 0; subnormals round the same way as normal numbers.
"""
import jax
import jax.numpy as jnp
import optax

from fp32_master import _norm_where


def split(m):
  """fp32 -> (bf16 param, int16 remainder) with bits32(m) == (bits16(p) << 16) + r."""
  u = jax.lax.bitcast_convert_type(jnp.asarray(m, jnp.float32), jnp.uint32)
  hi = (u + jnp.uint32(0x8000)) >> 16
  nan = jnp.isnan(m)
  hi = jnp.where(nan, u >> 16 | jnp.uint32(0x40), hi)  # keep NaN a (quiet) NaN, never inf
  r = (u - (hi << 16)).astype(jnp.int32)  # wraps mod 2**32 into [-32768, 32767]
  r = jnp.where(nan, 0, r)
  p = jax.lax.bitcast_convert_type(hi.astype(jnp.uint16), jnp.bfloat16)
  return p, r.astype(jnp.int16)


def join(p, r):
  """(bf16 param, int16 remainder) -> fp32 master, bit-exact."""
  hi = jax.lax.bitcast_convert_type(jnp.asarray(p, jnp.bfloat16), jnp.uint16).astype(jnp.uint32)
  u = (hi << 16) + r.astype(jnp.int32).astype(jnp.uint32)
  return jax.lax.bitcast_convert_type(u, jnp.float32)


def with_bf16_remainder(tx: optax.GradientTransformation) -> optax.GradientTransformation:

  def init(params):
    # bf16 params are exact fp32 masters with remainder 0. Fresh buffers (the state is donated).
    rem = jax.tree.map(lambda p: jnp.zeros(jnp.shape(p), jnp.int16), params)
    master = jax.tree.map(lambda p: jnp.asarray(p, jnp.float32), params)
    return (rem, tx.init(master), {"lora_a_update_norm": jnp.zeros((), jnp.float32),
                                   "lora_b_update_norm": jnp.zeros((), jnp.float32)})

  def update(updates, state, params=None):
    if params is None:
      raise ValueError("with_bf16_remainder needs params")
    rem, inner, _ = state
    master = jax.tree.map(join, params, rem)
    grads = jax.tree.map(lambda g: jnp.asarray(g, jnp.float32), updates)
    step, inner = tx.update(grads, inner, master)
    stats = {"lora_a_update_norm": _norm_where(step, "lora_a"),
             "lora_b_update_norm": _norm_where(step, "lora_b")}
    master = optax.apply_updates(master, step)
    pr = jax.tree.map(split, master)
    new_p = jax.tree.map(lambda x: x[0], pr, is_leaf=lambda x: isinstance(x, tuple))
    rem = jax.tree.map(lambda x: x[1], pr, is_leaf=lambda x: isinstance(x, tuple))
    # p + (new_p - p) in fp32 is exactly new_p (both bf16), so the bf16 cast in apply_updates is exact.
    delta = jax.tree.map(lambda n, p: jnp.asarray(n, jnp.float32) - jnp.asarray(p, jnp.float32), new_p, params)
    return delta, (rem, inner, stats)

  return optax.GradientTransformation(init, update)
