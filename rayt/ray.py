"""Ray batch container.

A :class:`Ray` is always a *batch* of N rays -- never a single ray. The whole
image's primary rays for one sample is a single ``Ray`` with ``N = H * W``.
Directions are intentionally kept un-normalized: the parameter ``t`` is in
direction-length units, matching the *Ray Tracing in One Weekend* reference.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Ray"]


class Ray:
    __slots__ = ("origin", "direction")

    def __init__(self, origin: np.ndarray, direction: np.ndarray):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.direction = np.asarray(direction, dtype=np.float64)

    def at(self, t: np.ndarray) -> np.ndarray:
        """Point along each ray at parameter ``t``.

        ``t`` has shape ``(N,)``; returns ``(N, 3)``.
        """
        return self.origin + np.asarray(t)[..., None] * self.direction

    @property
    def n(self) -> int:
        return self.origin.shape[0]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Ray(N={self.origin.shape[0]})"
