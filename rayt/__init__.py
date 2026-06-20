"""rayt -- a from-scratch, vectorized ray tracer in pure Python + NumPy.

PNG output is written by hand via stdlib ``zlib`` (no Pillow). The render path
depends on NumPy only.
"""

from __future__ import annotations

from .vmath import (
    vec,
    dot,
    cross,
    length,
    length_sq,
    normalize,
    reflect,
    refract,
)
from .ray import Ray
from .camera import Camera
from .hittable import Sphere, Plane, World, HitBatch
from .materials import Lambertian, Metal, Dielectric
from .render import render, sky, tonemap
from .png import write_png, encode_png
from .scenes import build_three_ball, build_book_cover

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # vec math
    "vec",
    "dot",
    "cross",
    "length",
    "length_sq",
    "normalize",
    "reflect",
    "refract",
    # core types
    "Ray",
    "Camera",
    "Sphere",
    "Plane",
    "World",
    "HitBatch",
    # materials
    "Lambertian",
    "Metal",
    "Dielectric",
    # render + output
    "render",
    "sky",
    "tonemap",
    "write_png",
    "encode_png",
    # scenes
    "build_three_ball",
    "build_book_cover",
]
