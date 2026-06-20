"""vec3 math core.

A "vec3" is not a class -- it is just a ``numpy.ndarray`` whose **last axis is
the component axis** (x, y, z). Every function here broadcasts over the leading
dimensions and reduces over ``axis=-1`` only. This is the load-bearing decision
of the whole renderer: the same code operates on a single vector ``(3,)`` or a
batch of a million ``(N, 3)`` with zero Python-level per-element dispatch.

Conventions
-----------
- single vec3       -> shape ``(3,)``
- batch of N vec3   -> shape ``(N, 3)``
- framebuffer       -> shape ``(H, W, 3)``

All arrays are ``float64`` for numerical headroom.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "vec",
    "dot",
    "cross",
    "length",
    "length_sq",
    "normalize",
    "reflect",
    "refract",
    "near_zero",
    "random_in_unit_sphere",
    "random_unit_vector",
    "random_in_unit_disk",
]


def vec(x: float, y: float, z: float) -> np.ndarray:
    """Construct a single ``(3,)`` float64 vector."""
    return np.array([x, y, z], dtype=np.float64)


def _u3(scalar_field: np.ndarray) -> np.ndarray:
    """Reshape a scalar field ``(...,)`` to ``(..., 1)`` so it broadcasts
    against a component field ``(..., 3)``."""
    return np.asarray(scalar_field)[..., None]


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Component-wise dot product reducing the last axis.

    ``(..., 3) . (..., 3) -> (...,)`` with no keepdims. Implemented with
    ``einsum`` so it is branchless and correct for any leading shape.
    """
    return np.einsum("...i,...i->...", a, b)


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Last-axis cross product."""
    return np.cross(a, b)


def length_sq(a: np.ndarray) -> np.ndarray:
    """Squared length ``(...,)``."""
    return dot(a, a)


def length(a: np.ndarray) -> np.ndarray:
    """Euclidean length ``(...,)``."""
    return np.sqrt(length_sq(a))


def normalize(a: np.ndarray) -> np.ndarray:
    """Unit vector along ``a``, safe against division by zero.

    Zero-length inputs are returned unchanged (as zero vectors) rather than
    producing NaNs.
    """
    a = np.asarray(a, dtype=np.float64)
    ln = length(a)
    safe = np.where(ln > 0.0, ln, 1.0)
    return a / _u3(safe)


def reflect(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Mirror ``v`` about the surface with unit normal ``n``.

    ``v - 2 (v . n) n``. Assumes ``n`` is unit length.
    """
    return v - 2.0 * _u3(dot(v, n)) * n


def refract(uv: np.ndarray, n: np.ndarray, eta_ratio: np.ndarray) -> np.ndarray:
    """Snell's-law refraction, vectorized over the last axis.

    Parameters
    ----------
    uv : unit incident direction ``(..., 3)``
    n : unit surface normal ``(..., 3)`` (pointing against ``uv``)
    eta_ratio : ratio ``eta_in / eta_out``, scalar or ``(...,)``

    Total internal reflection is handled by the caller (Dielectric.scatter)
    via a ``cannot_refract`` mask, so the ``sqrt(abs(...))`` here never yields a
    meaningful NaN.
    """
    cos_theta = np.minimum(dot(-uv, n), 1.0)
    r_perp = _u3(eta_ratio) * (uv + _u3(cos_theta) * n)
    r_par = -_u3(np.sqrt(np.abs(1.0 - length_sq(r_perp)))) * n
    return r_perp + r_par


def near_zero(a: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """True where a vector is near the zero vector (all components tiny).

    Returns a boolean field of shape ``(...,)`` -- any-reduced over the
    component axis.
    """
    return np.all(np.abs(a) < eps, axis=-1)


def random_in_unit_sphere(rng: np.random.Generator, n: int) -> np.ndarray:
    """``(n, 3)`` points uniformly inside the unit sphere (rejection)."""
    out = np.empty((n, 3), dtype=np.float64)
    filled = 0
    while filled < n:
        need = n - filled
        # Oversample; rejection acceptance rate is ~52%.
        batch = rng.uniform(-1.0, 1.0, size=(int(need * 2.2) + 8, 3))
        keep = batch[length_sq(batch) < 1.0]
        take = min(len(keep), need)
        out[filled:filled + take] = keep[:take]
        filled += take
    return out


def random_unit_vector(rng: np.random.Generator, n: int) -> np.ndarray:
    """``(n, 3)`` points uniformly on the unit sphere surface."""
    return normalize(random_in_unit_sphere(rng, n))


def random_in_unit_disk(rng: np.random.Generator, n: int) -> np.ndarray:
    """``(n, 3)`` points uniformly inside the unit disk in the xy-plane
    (z == 0). Used for thin-lens depth of field."""
    out = np.zeros((n, 3), dtype=np.float64)
    filled = 0
    while filled < n:
        need = n - filled
        batch = rng.uniform(-1.0, 1.0, size=(int(need * 1.6) + 8, 2))
        keep = batch[np.einsum("ij,ij->i", batch, batch) < 1.0]
        take = min(len(keep), need)
        out[filled:filled + take, 0:2] = keep[:take]
        filled += take
    return out
