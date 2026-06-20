"""Positionable camera with thin-lens depth of field.

Fully vectorized: ``get_rays`` builds primary rays for an entire batch of pixel
coordinates at once. ``aperture=0`` collapses the lens to a pinhole (everything
sharp); ``focus_dist`` sets the plane that stays sharp.
"""

from __future__ import annotations

import math

import numpy as np

from . import vmath as V
from .ray import Ray

__all__ = ["Camera"]


class Camera:
    def __init__(
        self,
        look_from,
        look_at,
        vup,
        vfov_deg,
        aspect,
        aperture=0.0,
        focus_dist=1.0,
    ):
        self.aspect = float(aspect)

        theta = math.radians(vfov_deg)
        h = math.tan(theta / 2.0)
        viewport_h = 2.0 * h
        viewport_w = self.aspect * viewport_h

        look_from = np.asarray(look_from, dtype=np.float64)
        look_at = np.asarray(look_at, dtype=np.float64)
        vup = np.asarray(vup, dtype=np.float64)

        view = look_from - look_at
        if V.length_sq(view) == 0.0:
            raise ValueError("look_from and look_at must differ (zero view direction)")
        if vfov_deg <= 0.0 or vfov_deg >= 180.0:
            raise ValueError(f"vfov_deg must be in (0, 180), got {vfov_deg}")
        if self.aspect <= 0.0:
            raise ValueError(f"aspect must be > 0, got {self.aspect}")
        if float(aperture) < 0.0:
            raise ValueError(f"aperture must be >= 0, got {aperture}")
        if float(focus_dist) <= 0.0:
            raise ValueError(f"focus_dist must be > 0, got {focus_dist}")

        self.w = V.normalize(view)
        u = V.cross(vup, self.w)
        if V.length_sq(u) == 0.0:
            raise ValueError(
                "vup is parallel to the view direction; cannot build a camera basis"
            )
        self.u = V.normalize(u)
        self.v = V.cross(self.w, self.u)

        self.origin = look_from
        self.horizontal = focus_dist * viewport_w * self.u
        self.vertical = focus_dist * viewport_h * self.v
        self.lower_left = (
            self.origin
            - self.horizontal / 2.0
            - self.vertical / 2.0
            - focus_dist * self.w
        )
        self.lens_radius = float(aperture) / 2.0

    def get_rays(self, s: np.ndarray, t: np.ndarray, rng) -> Ray:
        """Primary rays for pixel coords ``s, t`` (each ``(N,)`` in ``[0, 1]``)."""
        n = s.shape[0]
        if self.lens_radius > 0.0:
            rd = self.lens_radius * V.random_in_unit_disk(rng, n)
            offset = self.u * rd[:, 0:1] + self.v * rd[:, 1:2]
        else:
            offset = 0.0

        origin = self.origin + offset
        direction = (
            self.lower_left
            + s[:, None] * self.horizontal
            + t[:, None] * self.vertical
            - origin
        )
        return Ray(np.broadcast_to(origin, direction.shape).copy(), direction)
