"""Materials -- vectorized ``scatter`` for Lambertian, Metal, Dielectric.

Each material is a value object with array-friendly attributes. ``scatter``
consumes the *subset* of rays whose ``mat`` equals this material's id and
returns ``(scattered_dir, attenuation, ok)`` for that subset. All decisions use
``np.where`` selects (never per-ray Python branches), so one call shades a whole
sub-batch.
"""

from __future__ import annotations

import numpy as np

from . import vmath as V

__all__ = ["Lambertian", "Metal", "Dielectric"]


class Lambertian:
    """Diffuse (matte) surface. Scatters toward ``n + random_unit_vector``."""

    __slots__ = ("albedo",)

    def __init__(self, albedo):
        self.albedo = np.asarray(albedo, dtype=np.float64)

    def scatter(self, in_dir, p, n, front, rng):
        m = in_dir.shape[0]
        scatter_dir = n + V.random_unit_vector(rng, m)
        # Catch degenerate scatter directions (opposite the normal cancels out).
        degenerate = V.near_zero(scatter_dir)
        scatter_dir = np.where(degenerate[..., None], n, scatter_dir)
        atten = np.broadcast_to(self.albedo, (m, 3)).astype(np.float64)
        ok = np.ones(m, dtype=bool)
        return scatter_dir, atten, ok


class Metal:
    """Specular reflector with optional fuzz (glossy)."""

    __slots__ = ("albedo", "fuzz")

    def __init__(self, albedo, fuzz=0.0):
        self.albedo = np.asarray(albedo, dtype=np.float64)
        # Clamp to [0, 1]: fuzz < 0 is meaningless and fuzz > 1 over-scatters
        # below the surface. (RTIOW clamps the same way.)
        self.fuzz = min(max(float(fuzz), 0.0), 1.0)

    def scatter(self, in_dir, p, n, front, rng):
        m = in_dir.shape[0]
        reflected = V.reflect(V.normalize(in_dir), n)
        if self.fuzz > 0.0:
            reflected = reflected + self.fuzz * V.random_in_unit_sphere(rng, m)
        atten = np.broadcast_to(self.albedo, (m, 3)).astype(np.float64)
        # Absorb rays that scatter below the surface.
        ok = V.dot(reflected, n) > 0.0
        return reflected, atten, ok


class Dielectric:
    """Glass: refracts (Snell) with reflection on TIR / Schlick probability."""

    __slots__ = ("ior",)

    def __init__(self, ior):
        self.ior = float(ior)

    @staticmethod
    def _reflectance(cos, eta):
        # Schlick approximation.
        r0 = ((1.0 - eta) / (1.0 + eta)) ** 2
        return r0 + (1.0 - r0) * (1.0 - cos) ** 5

    def scatter(self, in_dir, p, n, front, rng):
        m = in_dir.shape[0]
        # Entering the surface: eta = 1/ior; exiting: eta = ior.
        eta = np.where(front, 1.0 / self.ior, self.ior)

        unit_dir = V.normalize(in_dir)
        cos_theta = np.minimum(V.dot(-unit_dir, n), 1.0)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))

        cannot_refract = (eta * sin_theta) > 1.0
        reflect_prob = self._reflectance(cos_theta, eta)
        choose_reflect = cannot_refract | (reflect_prob > rng.random(m))

        reflected = V.reflect(unit_dir, n)
        refracted = V.refract(unit_dir, n, eta)
        out_dir = np.where(choose_reflect[..., None], reflected, refracted)

        atten = np.ones((m, 3), dtype=np.float64)  # glass absorbs nothing
        ok = np.ones(m, dtype=bool)
        return out_dir, atten, ok
