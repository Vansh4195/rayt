"""Adversarial edge-case regression tests.

These pin down bugs that previously produced NaNs, invalid PNGs, silent black
renders, or cryptic tracebacks instead of clear errors. Every test here failed
before the corresponding fix.
"""

import warnings

import numpy as np
import pytest

from rayt import render, encode_png, Camera
from rayt.materials import Metal
from rayt.scenes import build_three_ball
from rayt.vmath import vec


# ---------------------------------------------------------------------------
# render(): single-pixel dimensions must not divide by zero -> NaN pixels.
# ---------------------------------------------------------------------------

def test_render_width_one_is_finite_no_warning():
    world, cam = build_three_ball(aspect=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any RuntimeWarning becomes an error
        img = render(world, cam, width=1, samples=2, max_depth=4, seed=0)
    assert img.shape == (1, 1, 3)
    assert img.dtype == np.uint8
    assert np.all(np.isfinite(img))


def test_render_height_one_is_finite_no_warning():
    # Very wide aspect forces height -> 1.
    world, cam = build_three_ball(aspect=64.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        img = render(world, cam, width=64, samples=2, max_depth=4, seed=0)
    assert img.shape[0] == 1
    assert np.all(np.isfinite(img))


def test_render_extreme_aspect_clamps_height_to_one():
    # aspect so large that round(width/aspect) == 0 before clamping.
    world, cam = build_three_ball(aspect=1000.0)
    img = render(world, cam, width=2, samples=1, max_depth=2, seed=0)
    assert img.shape[0] >= 1  # never a zero-row image


# ---------------------------------------------------------------------------
# render(): invalid parameters must raise, not silently emit garbage/NaN.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_width", [0, -4])
def test_render_rejects_nonpositive_width(bad_width):
    world, cam = build_three_ball(aspect=1.0)
    with pytest.raises(ValueError):
        render(world, cam, width=bad_width, samples=1, max_depth=2, seed=0)


def test_render_rejects_zero_samples():
    world, cam = build_three_ball(aspect=1.0)
    with pytest.raises(ValueError):
        render(world, cam, width=8, samples=0, max_depth=4, seed=0)


def test_render_rejects_zero_max_depth():
    world, cam = build_three_ball(aspect=1.0)
    with pytest.raises(ValueError):
        render(world, cam, width=8, samples=1, max_depth=0, seed=0)


# ---------------------------------------------------------------------------
# Camera: degenerate bases must raise instead of yielding a black render.
# ---------------------------------------------------------------------------

def test_camera_rejects_zero_view_direction():
    with pytest.raises(ValueError):
        Camera(look_from=vec(0, 0, 0), look_at=vec(0, 0, 0),
               vup=vec(0, 1, 0), vfov_deg=20, aspect=1.0)


def test_camera_rejects_vup_parallel_to_view():
    # Looking straight down with vup also pointing up -> cross product is zero.
    with pytest.raises(ValueError):
        Camera(look_from=vec(0, 1, 0), look_at=vec(0, 0, 0),
               vup=vec(0, 1, 0), vfov_deg=20, aspect=1.0)


@pytest.mark.parametrize("kw", [
    dict(vfov_deg=0.0),
    dict(vfov_deg=180.0),
    dict(aspect=0.0),
    dict(aperture=-0.1),
    dict(focus_dist=0.0),
])
def test_camera_rejects_out_of_range_params(kw):
    base = dict(look_from=vec(0, 0, 5), look_at=vec(0, 0, 0), vup=vec(0, 1, 0),
                vfov_deg=20.0, aspect=1.0, aperture=0.1, focus_dist=10.0)
    base.update(kw)
    with pytest.raises(ValueError):
        Camera(**base)


def test_camera_valid_basis_is_orthonormal():
    cam = Camera(look_from=vec(13, 2, 3), look_at=vec(0, 0, 0), vup=vec(0, 1, 0),
                 vfov_deg=20, aspect=16 / 9, aperture=0.1, focus_dist=10.0)
    for axis in (cam.u, cam.v, cam.w):
        assert np.isclose(np.linalg.norm(axis), 1.0)
    assert abs(float(np.dot(cam.u, cam.v))) < 1e-12
    assert abs(float(np.dot(cam.u, cam.w))) < 1e-12
    assert abs(float(np.dot(cam.v, cam.w))) < 1e-12


# ---------------------------------------------------------------------------
# encode_png: a zero-dimension image is not a valid PNG -> must reject.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(0, 4, 3), (4, 0, 3), (0, 0, 3)])
def test_encode_png_rejects_zero_dimension(shape):
    with pytest.raises(ValueError):
        encode_png(np.zeros(shape, dtype=np.uint8))


def test_encode_png_single_pixel_roundtrips():
    # 1x1 is the smallest *valid* PNG and must still encode/decode.
    from test_png import _decode_png
    img = np.array([[[10, 20, 30]]], dtype=np.uint8)
    decoded = _decode_png(encode_png(img))
    np.testing.assert_array_equal(decoded, img)


# ---------------------------------------------------------------------------
# Metal: fuzz must be clamped to [0, 1].
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fuzz,expected", [
    (-0.5, 0.0), (-1e9, 0.0), (0.3, 0.3), (1.0, 1.0), (5.0, 1.0),
])
def test_metal_fuzz_clamped(fuzz, expected):
    m = Metal(albedo=vec(0.5, 0.5, 0.5), fuzz=fuzz)
    assert m.fuzz == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Full pipeline: a tiny single-pixel render must still produce a valid PNG.
# ---------------------------------------------------------------------------

def test_single_pixel_render_writes_valid_png(tmp_path):
    from rayt import write_png
    from test_png import _decode_png
    world, cam = build_three_ball(aspect=1.0)
    img = render(world, cam, width=1, samples=2, max_depth=4, seed=0)
    p = tmp_path / "one.png"
    write_png(p, img)
    decoded = _decode_png(p.read_bytes())
    np.testing.assert_array_equal(decoded, img)


# ---------------------------------------------------------------------------
# Empty world: every ray misses -> sky only, never NaN.
# ---------------------------------------------------------------------------

def test_empty_world_renders_sky_only():
    from rayt import World
    cam = Camera(look_from=vec(0, 0, 5), look_at=vec(0, 0, 0), vup=vec(0, 1, 0),
                 vfov_deg=40, aspect=1.0)
    img = render(World([]), cam, width=16, samples=2, max_depth=4, seed=0)
    assert img.shape == (16, 16, 3)
    assert np.all(np.isfinite(img))
    # Top rows look up -> bluer than the bottom rows (sky gradient present).
    assert img[0, :, 2].mean() >= img[-1, :, 2].mean()


# ---------------------------------------------------------------------------
# CLI: invalid params must exit non-zero with a usage error, not write garbage.
# ---------------------------------------------------------------------------

def test_cli_rejects_bad_width(tmp_path):
    from rayt.cli import main
    out = tmp_path / "nope.png"
    with pytest.raises(SystemExit) as exc:
        main(["--scene", "three", "--width", "0", "--out", str(out)])
    assert exc.value.code != 0
    assert not out.exists()  # nothing written on failure


def test_cli_renders_three_scene(tmp_path):
    from rayt.cli import main
    out = tmp_path / "ok.png"
    rc = main(["--scene", "three", "--width", "32", "--samples", "2",
               "--max-depth", "6", "--out", str(out)])
    assert rc == 0
    assert out.exists() and out.stat().st_size > 8
