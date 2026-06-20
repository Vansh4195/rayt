"""Geometry: spheres, the ground plane, and the world (closest-hit).

Everything is struct-of-arrays and operates on a whole :class:`~rayt.ray.Ray`
batch at once. ``World.hit`` loops over the small, fixed set of objects (an
O(objects) Python loop, never O(rays)) and keeps the nearest hit per ray.

Materials are referenced by integer id (``mat``), an index into the World's
material table, so shading dispatch later stays fully vectorized.
"""

from __future__ import annotations

import numpy as np

from . import vmath as V
from .ray import Ray

__all__ = ["HitBatch", "Sphere", "Plane", "World"]


class HitBatch:
    """Closest-hit results for an entire ray batch (one row per ray)."""

    __slots__ = ("hit", "t", "p", "n", "front", "mat")

    def __init__(self, count: int):
        self.hit = np.zeros(count, dtype=bool)
        self.t = np.full(count, np.inf, dtype=np.float64)
        self.p = np.zeros((count, 3), dtype=np.float64)
        self.n = np.zeros((count, 3), dtype=np.float64)
        self.front = np.zeros(count, dtype=bool)
        self.mat = np.zeros(count, dtype=np.int64)


def _face_normal(direction, outward_n):
    """Return ``(front, n)`` where ``n`` faces against the incoming ray."""
    front = V.dot(direction, outward_n) < 0.0
    n = np.where(front[..., None], outward_n, -outward_n)
    return front, n


class Sphere:
    __slots__ = ("center", "radius", "material", "mat_id")

    def __init__(self, center, radius, material):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        self.material = material
        self.mat_id = -1  # assigned by World

    def hit(self, ray: Ray, t_min: float, t_max: np.ndarray):
        """Vectorized ray-sphere intersection over the whole batch.

        Returns ``(ok, t, p, n, front)`` where ``ok`` is the per-ray hit mask
        within ``[t_min, t_max]``. Uses the half-``b`` form for a clean
        discriminant.
        """
        oc = ray.origin - self.center
        a = V.length_sq(ray.direction)
        h = V.dot(oc, ray.direction)
        c = V.length_sq(oc) - self.radius * self.radius
        disc = h * h - a * c

        valid = disc > 0.0
        sd = np.sqrt(np.where(valid, disc, 0.0))  # avoid NaN on misses

        def in_range(r):
            return valid & (r > t_min) & (r < t_max)

        root = (-h - sd) / a
        use_far = ~in_range(root)
        root = np.where(use_far, (-h + sd) / a, root)
        ok = in_range(root)

        t = np.where(ok, root, np.inf)
        p = ray.at(np.where(ok, t, 0.0))
        outward = (p - self.center) / self.radius
        front, n = _face_normal(ray.direction, outward)
        return ok, t, p, n, front


class Plane:
    """Infinite plane (the ground). Solved via ``t = (P0 - O).N / (D.N)``."""

    __slots__ = ("point", "normal", "material", "mat_id")

    def __init__(self, point, normal, material):
        self.point = np.asarray(point, dtype=np.float64)
        self.normal = V.normalize(np.asarray(normal, dtype=np.float64))
        self.material = material
        self.mat_id = -1

    def hit(self, ray: Ray, t_min: float, t_max: np.ndarray):
        denom = V.dot(ray.direction, self.normal)
        parallel = np.abs(denom) < 1e-9
        safe_denom = np.where(parallel, 1.0, denom)
        t = V.dot(self.point - ray.origin, self.normal) / safe_denom
        ok = (~parallel) & (t > t_min) & (t < t_max)

        t = np.where(ok, t, np.inf)
        p = ray.at(np.where(ok, t, 0.0))
        outward = np.broadcast_to(self.normal, ray.direction.shape)
        front, n = _face_normal(ray.direction, outward)
        return ok, t, p, n, front


class World:
    """Container of hittables with a batched closest-hit query."""

    def __init__(self, objects):
        self.objects = list(objects)
        # Build the material table; assign each object a material id.
        self.materials = []
        for obj in self.objects:
            obj.mat_id = len(self.materials)
            self.materials.append(obj.material)

    def hit(self, ray: Ray, t_min: float, t_max) -> HitBatch:
        n = ray.origin.shape[0]
        best = HitBatch(n)
        if isinstance(t_max, (int, float)):
            t_max = np.full(n, t_max, dtype=np.float64)

        for obj in self.objects:
            ok, t, p, nrm, front = obj.hit(ray, t_min, t_max)
            closer = ok & (t < best.t)
            if not closer.any():
                continue
            c1 = closer[..., None]
            best.t = np.where(closer, t, best.t)
            best.p = np.where(c1, p, best.p)
            best.n = np.where(c1, nrm, best.n)
            best.front = np.where(closer, front, best.front)
            best.mat = np.where(closer, obj.mat_id, best.mat)
            best.hit = best.hit | closer
        return best
