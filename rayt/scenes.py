"""Scene factories -- the classic RTIOW spheres scenes.

``build_three_ball`` is the fast 4-object smoke scene.
``build_book_cover`` is the iconic field of small random spheres in front of the
three hero balls (glass, diffuse, metal): the "classic spheres scene."
"""

from __future__ import annotations

import numpy as np

from .vmath import vec
from .camera import Camera
from .hittable import Sphere, Plane, World
from .materials import Lambertian, Metal, Dielectric

__all__ = ["build_three_ball", "build_book_cover"]


def build_three_ball(aspect: float = 16 / 9):
    """Ground plane + three hero spheres. Returns ``(world, cam)``."""
    world = World(
        [
            Plane(
                point=vec(0, 0, 0),
                normal=vec(0, 1, 0),
                material=Lambertian(albedo=vec(0.5, 0.5, 0.5)),
            ),
            Sphere(center=vec(0, 1, 0), radius=1.0, material=Dielectric(ior=1.5)),
            Sphere(
                center=vec(-4, 1, 0),
                radius=1.0,
                material=Lambertian(albedo=vec(0.4, 0.2, 0.1)),
            ),
            Sphere(
                center=vec(4, 1, 0),
                radius=1.0,
                material=Metal(albedo=vec(0.7, 0.6, 0.5), fuzz=0.0),
            ),
        ]
    )
    cam = Camera(
        look_from=vec(13, 2, 3),
        look_at=vec(0, 0, 0),
        vup=vec(0, 1, 0),
        vfov_deg=20,
        aspect=aspect,
        aperture=0.1,
        focus_dist=10.0,
    )
    return world, cam


def build_book_cover(aspect: float = 16 / 9, seed: int = 1):
    """The full cover scene: ground + a grid of ~480 random small spheres +
    the three hero balls. Returns ``(world, cam)``."""
    rng = np.random.default_rng(seed)
    objects = [
        Plane(
            point=vec(0, 0, 0),
            normal=vec(0, 1, 0),
            material=Lambertian(albedo=vec(0.5, 0.5, 0.5)),
        )
    ]

    avoid = np.array([4.0, 0.2, 0.0])  # keep clear of the metal hero ball
    for a in range(-11, 11):
        for b in range(-11, 11):
            choose = rng.random()
            center = np.array(
                [a + 0.9 * rng.random(), 0.2, b + 0.9 * rng.random()]
            )
            if np.linalg.norm(center - avoid) <= 0.9:
                continue

            if choose < 0.8:  # diffuse
                albedo = rng.random(3) * rng.random(3)
                mat = Lambertian(albedo=albedo)
            elif choose < 0.95:  # metal
                albedo = 0.5 * (1.0 + rng.random(3))
                fuzz = 0.5 * rng.random()
                mat = Metal(albedo=albedo, fuzz=fuzz)
            else:  # glass
                mat = Dielectric(ior=1.5)

            objects.append(Sphere(center=center, radius=0.2, material=mat))

    # Three hero spheres.
    objects.append(Sphere(center=vec(0, 1, 0), radius=1.0, material=Dielectric(ior=1.5)))
    objects.append(
        Sphere(center=vec(-4, 1, 0), radius=1.0, material=Lambertian(albedo=vec(0.4, 0.2, 0.1)))
    )
    objects.append(
        Sphere(center=vec(4, 1, 0), radius=1.0, material=Metal(albedo=vec(0.7, 0.6, 0.5), fuzz=0.0))
    )

    world = World(objects)
    cam = Camera(
        look_from=vec(13, 2, 3),
        look_at=vec(0, 0, 0),
        vup=vec(0, 1, 0),
        vfov_deg=20,
        aspect=aspect,
        aperture=0.1,
        focus_dist=10.0,
    )
    return world, cam
