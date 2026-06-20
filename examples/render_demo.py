"""THE DEMO -- builds the classic spheres scene, renders, writes out.png.

Run directly:

    python examples/render_demo.py

Exits 0, prints the dimensions, and leaves a viewable ``out.png`` on disk.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running from a checkout without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rayt import render, write_png  # noqa: E402
from rayt.scenes import build_book_cover  # noqa: E402


def main() -> int:
    world, cam = build_book_cover(aspect=16 / 9, seed=1)

    t0 = time.perf_counter()
    img = render(world, cam, width=400, samples=64, max_depth=50, seed=0)
    dt = time.perf_counter() - t0

    out = Path(__file__).resolve().parent.parent / "out.png"
    n = write_png(out, img)

    assert out.exists() and n > 1000, "PNG was not produced"
    print(
        f"wrote {out.name}  ({img.shape[1]}x{img.shape[0]}, {n} bytes) "
        f"in {dt:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
