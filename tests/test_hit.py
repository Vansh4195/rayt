"""Geometry tests -- analytically known ray/sphere and ray/plane hits."""

import numpy as np
import pytest

import rayt.vmath as V
from rayt.ray import Ray
from rayt.hittable import Sphere, Plane, World
from rayt.materials import Lambertian


def _mat():
    return Lambertian(albedo=V.vec(0.5, 0.5, 0.5))


def test_ray_at():
    r = Ray(np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]))
    np.testing.assert_allclose(r.at(np.array([2.0]))[0], V.vec(2, 0, 0))


def test_sphere_head_on_hit():
    # Unit sphere at z=-5, ray down -z from origin -> hits front face at z=-4.
    sph = Sphere(center=V.vec(0, 0, -5), radius=1.0, material=_mat())
    ray = Ray(np.array([[0.0, 0, 0]]), np.array([[0.0, 0, -1.0]]))
    ok, t, p, n, front = sph.hit(ray, 1e-3, np.array([np.inf]))
    assert bool(ok[0])
    assert t[0] == pytest.approx(4.0)
    np.testing.assert_allclose(p[0], V.vec(0, 0, -4), atol=1e-9)
    np.testing.assert_allclose(n[0], V.vec(0, 0, 1), atol=1e-9)  # faces the ray
    assert bool(front[0])


def test_sphere_miss():
    sph = Sphere(center=V.vec(0, 0, -5), radius=1.0, material=_mat())
    ray = Ray(np.array([[5.0, 0, 0]]), np.array([[0.0, 0, -1.0]]))
    ok, *_ = sph.hit(ray, 1e-3, np.array([np.inf]))
    assert not bool(ok[0])


def test_sphere_from_inside_uses_far_root_and_back_face():
    # Origin at sphere center, looking +x: first valid root is the far wall.
    sph = Sphere(center=V.vec(0, 0, 0), radius=2.0, material=_mat())
    ray = Ray(np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]))
    ok, t, p, n, front = sph.hit(ray, 1e-3, np.array([np.inf]))
    assert bool(ok[0])
    assert t[0] == pytest.approx(2.0)
    assert not bool(front[0])  # we hit the inner (back) face
    # Corrected normal must face against the ray direction (i.e. -x).
    assert V.dot(n[0], ray.direction[0]) < 0


def test_sphere_respects_t_max():
    sph = Sphere(center=V.vec(0, 0, -5), radius=1.0, material=_mat())
    ray = Ray(np.array([[0.0, 0, 0]]), np.array([[0.0, 0, -1.0]]))
    ok, *_ = sph.hit(ray, 1e-3, np.array([2.0]))  # closest hit at 4 > 2
    assert not bool(ok[0])


def test_plane_hit():
    plane = Plane(point=V.vec(0, 0, 0), normal=V.vec(0, 1, 0), material=_mat())
    ray = Ray(np.array([[0.0, 5.0, 0.0]]), np.array([[0.0, -1.0, 0.0]]))
    ok, t, p, n, front = plane.hit(ray, 1e-3, np.array([np.inf]))
    assert bool(ok[0])
    assert t[0] == pytest.approx(5.0)
    np.testing.assert_allclose(p[0], V.vec(0, 0, 0), atol=1e-9)
    np.testing.assert_allclose(n[0], V.vec(0, 1, 0), atol=1e-9)
    assert bool(front[0])


def test_plane_parallel_miss():
    plane = Plane(point=V.vec(0, 0, 0), normal=V.vec(0, 1, 0), material=_mat())
    ray = Ray(np.array([[0.0, 5.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    ok, *_ = plane.hit(ray, 1e-3, np.array([np.inf]))
    assert not bool(ok[0])


def test_world_keeps_closest():
    near = Sphere(center=V.vec(0, 0, -3), radius=0.5, material=_mat())
    far = Sphere(center=V.vec(0, 0, -10), radius=0.5, material=_mat())
    world = World([far, near])  # deliberately list far first
    ray = Ray(np.array([[0.0, 0, 0]]), np.array([[0.0, 0, -1.0]]))
    hb = world.hit(ray, 1e-3, np.inf)
    assert bool(hb.hit[0])
    assert hb.t[0] == pytest.approx(2.5)  # near sphere front face
    assert hb.mat[0] == near.mat_id


def test_world_batch_mixed():
    sph = Sphere(center=V.vec(0, 0, -5), radius=1.0, material=_mat())
    world = World([sph])
    origins = np.array([[0.0, 0, 0], [10.0, 0, 0]])  # one hit, one miss
    dirs = np.array([[0.0, 0, -1.0], [0.0, 0, -1.0]])
    hb = world.hit(Ray(origins, dirs), 1e-3, np.inf)
    np.testing.assert_array_equal(hb.hit, [True, False])
    assert np.isinf(hb.t[1])
