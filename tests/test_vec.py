import numpy as np
import pytest

import rayt.vmath as V


def test_vec_shape_dtype():
    a = V.vec(1, 2, 3)
    assert a.shape == (3,)
    assert a.dtype == np.float64


def test_dot_single_and_batch():
    a = V.vec(1, 0, 0)
    b = V.vec(0, 1, 0)
    assert V.dot(a, b) == pytest.approx(0.0)
    assert V.dot(a, a) == pytest.approx(1.0)

    batch_a = np.array([[1, 2, 3], [0, 0, 1]], dtype=float)
    batch_b = np.array([[4, 5, 6], [0, 0, 2]], dtype=float)
    out = V.dot(batch_a, batch_b)
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [32.0, 2.0])


def test_cross():
    x = V.vec(1, 0, 0)
    y = V.vec(0, 1, 0)
    np.testing.assert_allclose(V.cross(x, y), V.vec(0, 0, 1))


def test_length_and_normalize():
    a = V.vec(3, 4, 0)
    assert V.length(a) == pytest.approx(5.0)
    assert V.length_sq(a) == pytest.approx(25.0)
    n = V.normalize(a)
    assert V.length(n) == pytest.approx(1.0)


def test_normalize_zero_safe():
    z = V.vec(0, 0, 0)
    out = V.normalize(z)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, z)


def test_normalize_batch():
    batch = np.array([[3, 4, 0], [0, 0, 5], [0, 0, 0]], dtype=float)
    out = V.normalize(batch)
    lens = V.length(out)
    np.testing.assert_allclose(lens[:2], [1.0, 1.0])
    assert lens[2] == pytest.approx(0.0)  # zero stays zero


def test_reflect_identity():
    # Reflecting a downward ray off a flat upward normal flips the y component.
    v = V.vec(1, -1, 0)
    n = V.vec(0, 1, 0)
    r = V.reflect(v, n)
    np.testing.assert_allclose(r, V.vec(1, 1, 0))


def test_reflect_preserves_length_for_unit_normal():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(50, 3))
    n = V.normalize(rng.normal(size=(50, 3)))
    r = V.reflect(v, n)
    np.testing.assert_allclose(V.length(r), V.length(v))


def test_refract_straight_through():
    # eta = 1 (no index change) on a head-on ray must pass straight through.
    uv = V.normalize(V.vec(0, -1, 0))
    n = V.vec(0, 1, 0)
    out = V.refract(uv[None, :], n[None, :], np.array([1.0]))
    np.testing.assert_allclose(out[0], uv, atol=1e-9)


def test_refract_bends_toward_normal():
    # Going into a denser medium (eta < 1) bends the ray toward the normal:
    # the transmitted angle is smaller than the incident angle.
    inc = V.normalize(V.vec(1, -1, 0))
    n = V.vec(0, 1, 0)
    eta = np.array([1.0 / 1.5])
    out = V.refract(inc[None, :], n[None, :], eta)[0]
    out = V.normalize(out)
    cos_in = abs(V.dot(inc, -n))
    cos_out = abs(V.dot(out, -n))
    assert cos_out > cos_in  # closer to the normal


def test_near_zero():
    assert bool(V.near_zero(V.vec(0, 0, 0)))
    assert not bool(V.near_zero(V.vec(1, 0, 0)))
    batch = np.array([[0, 0, 0], [1e-12, 0, 0], [1, 0, 0]], dtype=float)
    np.testing.assert_array_equal(V.near_zero(batch), [True, True, False])


def test_random_samplers_in_bounds():
    rng = np.random.default_rng(42)
    s = V.random_in_unit_sphere(rng, 1000)
    assert s.shape == (1000, 3)
    assert np.all(V.length_sq(s) < 1.0)

    u = V.random_unit_vector(rng, 1000)
    np.testing.assert_allclose(V.length(u), np.ones(1000), atol=1e-9)

    d = V.random_in_unit_disk(rng, 1000)
    assert np.all(d[:, 2] == 0.0)
    assert np.all(d[:, 0] ** 2 + d[:, 1] ** 2 < 1.0)
