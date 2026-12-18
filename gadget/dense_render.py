"""A dense, TPU-shaped renderer for Kinetix states: every pixel tests every shape (no patches,
no scatters), painter's order, palette lookup at the end, output channel-first uint8 so the
TPU does not pad a minor dim of 3 to 128. Joints and thrusters are not drawn; shape outlines
are not drawn. Colours follow kinetix/render/renderer_pixels.py.

usage: python dense_render.py --batches 4096,16384,65536 [--compare]
"""
import argparse, json, os, time

import jax
import jax.numpy as jnp
import numpy as np

ROLE = jnp.array([[160, 160, 160], [0, 204, 0], [0, 102, 204], [255, 102, 102]], jnp.float32)
FIXATED = jnp.array([80, 80, 80], jnp.float32)
BG = jnp.array([255, 255, 255], jnp.float32)


def _colour(role, inv_mass):
    base = ROLE[role]
    f = (inv_mass == 0).astype(jnp.int32)
    nn_ = (role != 0).astype(jnp.int32)
    opts = jnp.stack([base, base, jnp.broadcast_to(FIXATED, base.shape), base * 0.5])
    return opts[2 * f + nn_]


def make_dense_render(static, res=64, world=5.0, palette="gather"):
    nfix = static.num_static_fixated_polys
    c = (jnp.arange(res, dtype=jnp.float32) + 0.5) * (world / res)
    px, py = jnp.meshgrid(c, c, indexing="ij")  # image[x, y], like the Kinetix renderer

    def render(state):
        poly, circ = state.polygon, state.circle
        ids = jnp.zeros((res, res), jnp.int32)  # 0 = background
        # polygons: inside test in local frame against clockwise edges
        cs, sn = jnp.cos(poly.rotation), jnp.sin(poly.rotation)
        dx = px[None] - poly.position[:, 0, None, None]
        dy = py[None] - poly.position[:, 1, None, None]
        lx = cs[:, None, None] * dx + sn[:, None, None] * dy
        ly = -sn[:, None, None] * dx + cs[:, None, None] * dy
        V = poly.vertices  # (P, maxv, 2)
        nv = poly.n_vertices
        k = jnp.arange(V.shape[1])
        nxt = (k[None, :] + 1) % nv[:, None]
        v1 = V
        v2 = jnp.take_along_axis(V, nxt[..., None], axis=1)
        ex, ey = (v2 - v1)[..., 0], (v2 - v1)[..., 1]
        cross = ex[:, :, None, None] * (ly[:, None] - v1[:, :, 1, None, None]) - ey[:, :, None, None] * (
            lx[:, None] - v1[:, :, 0, None, None])
        ok = (cross <= 0) | (k[None, :, None, None] >= nv[:, None, None, None])
        inside_p = ok.all(axis=1)  # (P, res, res)
        draw_p = poly.active.at[1:nfix].set(False).at[0].set(True)
        for i in range(inside_p.shape[0]):
            ids = jnp.where(inside_p[i] & draw_p[i], i + 1, ids)
        # circles on top
        P = inside_p.shape[0]
        d2 = (px[None] - circ.position[:, 0, None, None]) ** 2 + (py[None] - circ.position[:, 1, None, None]) ** 2
        inside_c = d2 <= circ.radius[:, None, None] ** 2
        for j in range(inside_c.shape[0]):
            ids = jnp.where(inside_c[j] & circ.active[j], P + 1 + j, ids)
        pal = jnp.concatenate([BG[None], jax.vmap(_colour)(state.polygon_shape_roles, poly.inverse_mass),
                               jax.vmap(_colour)(state.circle_shape_roles, circ.inverse_mass)])  # (1+P+C, 3)
        if palette == "gather":
            img = jnp.take(pal.T.astype(jnp.uint8), ids, axis=1)  # (3, res, res)
        else:  # select-sum over the <= 10 palette entries, no gather
            onehot = (ids[None] == jnp.arange(pal.shape[0])[:, None, None]).astype(jnp.float32)  # (K, res, res)
            img = jnp.einsum("kc,khw->chw", pal, onehot, precision="highest").astype(jnp.uint8)
        return img

    return render


if __name__ == "__main__":
    from kinetix.environment import (EnvParams, UEDParams, make_kinetix_env, sample_kinetix_level,
                                     static_env_params_from_size, ActionType, ObservationType)
    from kinetix.render import make_render_pixels

    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="4096,16384,65536")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--palette", default="gather", choices=["gather", "select"])
    p.add_argument("--out", default="runs/results.jsonl")
    a = p.parse_args()
    env_params = EnvParams()
    static = static_env_params_from_size("m")
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, env_params, static)
    samp = jax.jit(jax.vmap(lambda k: sample_kinetix_level(k, env.physics_engine, env_params, static, UEDParams())))
    n0 = min(1024, max(int(b) for b in a.batches.split(",")))
    base = samp(jax.random.split(jax.random.PRNGKey(1), n0))

    if a.compare:  # agreement with JaxGL at the same 64 px / 5.33 world-unit framing as bench.py --res 64
        ref = jax.jit(jax.vmap(make_render_pixels(env_params.replace(pixels_per_unit=48),
                                                  static.replace(screen_dim=(256, 256), downscale=4))))
        mine = jax.jit(jax.vmap(make_dense_render(static, 64, 64 / 12)))
        r = np.asarray(ref(jax.tree.map(lambda x: x[:64], base))).astype(np.float32)
        m = np.asarray(mine(jax.tree.map(lambda x: x[:64], base))).transpose(0, 2, 3, 1).astype(np.float32)
        agree = float((np.abs(r - m).max(-1) < 30).mean())
        np.savez_compressed("runs/render_compare.npz", ref=r[:8].astype(np.uint8), dense=m[:8].astype(np.uint8))
        rec = dict(mode="dense_vs_jaxgl", pixel_agreement=round(agree, 4), n=64)
        print(json.dumps(rec)); open(a.out, "a").write(json.dumps(rec) + "\n")

    r = jax.jit(jax.vmap(make_dense_render(static, a.res, palette=a.palette)))
    for B in [int(b) for b in a.batches.split(",")]:
        try:
            st = jax.tree.map(lambda x: jnp.tile(x, (B // n0,) + (1,) * (x.ndim - 1)), base)
            t0 = time.perf_counter(); jax.block_until_ready(r(st)); comp = time.perf_counter() - t0
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); img = r(st); jax.block_until_ready(img); ts.append(time.perf_counter() - t0)
            t = min(ts)
            mem = jax.devices()[0].memory_stats() or {}
            rec = dict(mode="dense_render", palette=a.palette, batch=B, res=a.res, out_shape=list(img.shape[1:]), compile_s=round(comp, 2),
                       wall_s=round(t, 4), frames_per_s=round(B / t, 1),
                       peak_hbm_gb=round(mem.get("peak_bytes_in_use", 0) / 2**30, 2), device=jax.devices()[0].device_kind)
        except Exception as e:
            rec = dict(mode="dense_render", batch=B, res=a.res, error=f"{type(e).__name__}: {str(e)[:200]}")
        print(json.dumps(rec), flush=True)
        open(a.out, "a").write(json.dumps(rec) + "\n")
