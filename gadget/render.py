"""Frame strips and GIFs of a true-sim trajectory with the dense renderer (no joints/thrusters drawn,
so joint pins are marked as small black dots here)."""
import numpy as np
import jax
from PIL import Image, ImageDraw

from .core import STATIC
from .dense_render import make_dense_render

RES = 200
_render = jax.jit(make_dense_render(STATIC, RES, 5.0))


def _frame(state, label=None):
    img = np.asarray(_render(state)).transpose(2, 1, 0)[::-1]  # (3,x,y) -> (y,x,3), y up
    im = Image.fromarray(np.ascontiguousarray(img))
    d = ImageDraw.Draw(im)
    j = state.joint
    for k in range(len(np.asarray(j.active))):
        if bool(j.active[k]):
            x, y = np.asarray(j.global_position[k]) if hasattr(j, "global_position") else (0, 0)
            px, py = x / 5 * RES, RES - y / 5 * RES
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(0, 0, 0))
    for k in range(len(np.asarray(state.thruster.active))):
        if bool(state.thruster.active[k]):
            x, y = np.asarray(state.thruster.global_position[k])
            px, py = x / 5 * RES, RES - y / 5 * RES
            d.rectangle([px - 3, py - 3, px + 3, py + 3], fill=(255, 140, 0))
    if label:
        d.text((4, 4), label, fill=(0, 0, 0))
    d.rectangle([0, 0, RES - 1, RES - 1], outline=(0, 0, 0))
    return im


def frames(traj, times, st0=None):
    out = []
    for t in times:
        s = jax.tree.map(lambda x: x[t], traj) if t >= 0 else st0
        out.append(_frame(s, f"t={max(t, 0)}"))
    return out


def strip(traj, path, st0=None, times=(-1, 40, 80, 140, 220, 299), title=None):
    fr = frames(traj, times, st0)
    top = 18 if title else 0
    W = Image.new("RGB", (RES * len(fr) + 4 * (len(fr) - 1), RES + top), (255, 255, 255))
    if title:
        ImageDraw.Draw(W).text((4, 3), title, fill=(0, 0, 0))
    for i, f in enumerate(fr):
        W.paste(f, (i * (RES + 4), top))
    W.save(path)
    return W


def gif(traj, path, every=4, n=300):
    fr = [_frame(jax.tree.map(lambda x: x[t], traj), f"t={t}") for t in range(0, n, every)]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=66, loop=0)
