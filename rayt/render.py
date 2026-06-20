"""The render loop -- iterative "batch peeling" path tracer.

Instead of recursing ``ray_color(ray, depth)`` once per pixel (which would be
~10^9 Python-level ray-ops for a real image), we trace the entire frame's rays
as one giant array and bounce them together. Rays that hit the sky or die
(absorbed / depth-exhausted) are peeled off the active set each bounce, so the
working batch shrinks as the image converges.

``render`` is the only module that touches both geometry and shading; that keeps
the rest of the package a clean DAG.
"""

from __future__ import annotations

import numpy as np

from . import vmath as V
from .ray import Ray

__all__ = ["render", "sky", "tonemap"]

_SKY_TOP = np.array([0.5, 0.7, 1.0], dtype=np.float64)
_SKY_BOTTOM = np.array([1.0, 1.0, 1.0], dtype=np.float64)


def sky(direction: np.ndarray) -> np.ndarray:
    """Background gradient: white at the horizon -> blue overhead."""
    unit = V.normalize(direction)
    a = 0.5 * (unit[:, 1] + 1.0)
    return (1.0 - a)[:, None] * _SKY_BOTTOM + a[:, None] * _SKY_TOP


def _pixel_uv(height: int, width: int, rng: np.random.Generator):
    """Jittered ``(u, v)`` in ``[0, 1]`` for every pixel, row-major.

    Row 0 is the *top* of the image, so ``v`` decreases as the row index grows.
    """
    js = np.arange(width, dtype=np.float64)
    is_ = np.arange(height, dtype=np.float64)
    jj, ii = np.meshgrid(js, is_)  # both (H, W)
    jj = jj.ravel()
    ii = ii.ravel()
    n = jj.size
    du = rng.random(n)
    dv = rng.random(n)
    # Map pixel index -> [0, 1] across the *span* of pixels. Guard the 1-pixel
    # case (where the span is zero) so a single column/row does not divide by
    # zero and emit NaN UVs.
    u_span = (width - 1) if width > 1 else 1.0
    v_span = (height - 1) if height > 1 else 1.0
    u = (jj + du) / u_span
    v = (height - 1 - ii + dv) / v_span
    return u, v


def _scatter_dispatch(world, ray, hb, live, rng):
    """Shade the live subset, dispatching per material id.

    Returns full-width arrays ``(new_dir (N,3), atten (N,3), ok (N,) bool)``;
    entries where ``live`` is False are left as identity/zero and ``ok`` False.
    """
    n = ray.origin.shape[0]
    new_dir = np.zeros((n, 3), dtype=np.float64)
    atten = np.zeros((n, 3), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)

    live_idx = np.nonzero(live)[0]
    mat_live = hb.mat[live_idx]

    for mat_id, material in enumerate(world.materials):
        sel = live_idx[mat_live == mat_id]
        if sel.size == 0:
            continue
        d, a, o = material.scatter(
            ray.direction[sel],
            hb.p[sel],
            hb.n[sel],
            hb.front[sel],
            rng,
        )
        new_dir[sel] = d
        atten[sel] = a
        ok[sel] = o
    return new_dir, atten, ok


def render(world, cam, width, samples, max_depth, seed=0):
    """Render ``world`` through ``cam`` -> ``(H, W, 3)`` uint8 framebuffer."""
    width = int(width)
    samples = int(samples)
    max_depth = int(max_depth)
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")

    rng = np.random.default_rng(seed)
    height = int(round(width / cam.aspect))
    if height < 1:
        # An extreme aspect ratio can round the derived height to 0; a 0-row
        # image is not a valid PNG. Clamp to at least one scanline.
        height = 1
    n = height * width

    accum = np.zeros((n, 3), dtype=np.float64)

    for _s in range(samples):
        u, v = _pixel_uv(height, width, rng)
        ray = cam.get_rays(u, v, rng)

        throughput = np.ones((n, 3), dtype=np.float64)
        idx = np.arange(n)  # indices (into the full frame) of active rays

        for _depth in range(max_depth):
            if idx.size == 0:
                break

            hb = world.hit(ray, 1e-3, np.inf)
            miss = ~hb.hit

            if miss.any():
                miss_global = idx[miss]
                accum[miss_global] += (
                    throughput[miss_global] * sky(ray.direction[miss])
                )

            live = ~miss
            if not live.any():
                break

            new_dir, atten, ok = _scatter_dispatch(world, ray, hb, live, rng)

            live_global = idx[live]
            throughput[live_global] *= atten[live]

            keep = live & ok  # rays that hit *and* scattered successfully
            keep_global = idx[keep]
            ray = Ray(hb.p[keep], new_dir[keep])
            idx = keep_global
        # depth-exhausted rays contribute black (no addition) -- matches the book

    fb = accum / float(samples)
    return tonemap(fb).reshape(height, width, 3)


def tonemap(fb_linear: np.ndarray) -> np.ndarray:
    """Linear -> gamma-2 -> clip -> uint8."""
    out = np.sqrt(np.clip(fb_linear, 0.0, None))  # gamma 2.0
    out = np.clip(out, 0.0, 1.0)
    return (out * 255.0 + 0.5).astype(np.uint8)
