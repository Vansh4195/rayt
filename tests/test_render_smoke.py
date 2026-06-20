"""End-to-end smoke test: render tiny, assert a valid non-blank PNG, fast."""

import time

import numpy as np

from rayt import render, encode_png
from rayt.scenes import build_three_ball, build_book_cover

from test_png import _decode_png  # reuse the no-Pillow decoder


def test_render_smoke_three_ball():
    world, cam = build_three_ball(aspect=16 / 9)
    t0 = time.perf_counter()
    img = render(world, cam, width=32, samples=2, max_depth=8, seed=0)
    dt = time.perf_counter() - t0

    h, w, c = img.shape
    assert (w, c) == (32, 3)
    assert h == round(32 / (16 / 9))
    assert img.dtype == np.uint8
    assert dt < 5.0, f"smoke render too slow: {dt:.2f}s"

    # Not blank: more than a handful of distinct colors present.
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 10
    # The sky must be visible somewhere (high blue in the upper rows).
    assert img[0, :, 2].max() > 100

    # The bytes must form a valid, decodable PNG.
    decoded = _decode_png(encode_png(img))
    np.testing.assert_array_equal(decoded, img)


def test_render_determinism():
    world, cam = build_three_ball(aspect=16 / 9)
    a = render(world, cam, width=24, samples=2, max_depth=6, seed=123)
    b = render(world, cam, width=24, samples=2, max_depth=6, seed=123)
    np.testing.assert_array_equal(a, b)


def test_render_book_cover_runs():
    # Exercises the full ~480-sphere scene at tiny resolution.
    world, cam = build_book_cover(aspect=16 / 9, seed=1)
    img = render(world, cam, width=24, samples=1, max_depth=4, seed=0)
    assert img.shape[1] == 24
    assert img.dtype == np.uint8
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 5
