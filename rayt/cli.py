"""Command-line entry point: ``rayt --scene book --width 400 ...``."""

from __future__ import annotations

import argparse
import time

from .render import render
from .png import write_png
from .scenes import build_three_ball, build_book_cover

_SCENES = {
    "three": build_three_ball,
    "book": build_book_cover,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rayt",
        description="A from-scratch vectorized ray tracer (NumPy + stdlib zlib).",
    )
    p.add_argument("--scene", choices=sorted(_SCENES), default="book",
                   help="scene to render (default: book)")
    p.add_argument("--width", type=int, default=400, help="image width in pixels")
    p.add_argument("--samples", type=int, default=64, help="samples per pixel")
    p.add_argument("--max-depth", type=int, default=50, help="max bounces per ray")
    p.add_argument("--aspect", type=float, default=16 / 9, help="aspect ratio")
    p.add_argument("--seed", type=int, default=0, help="RNG seed (deterministic)")
    p.add_argument("--out", default="out.png", help="output PNG path")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        factory = _SCENES[args.scene]
        if args.scene == "book":
            world, cam = factory(aspect=args.aspect, seed=1)
        else:
            world, cam = factory(aspect=args.aspect)

        t0 = time.perf_counter()
        img = render(
            world,
            cam,
            width=args.width,
            samples=args.samples,
            max_depth=args.max_depth,
            seed=args.seed,
        )
    except ValueError as e:
        parser.error(str(e))  # prints usage + message, exits with code 2
    dt = time.perf_counter() - t0
    n = write_png(args.out, img)
    h, w, _ = img.shape
    print(
        f"rendered scene={args.scene} {w}x{h} "
        f"spp={args.samples} depth={args.max_depth} "
        f"in {dt:.2f}s -> {args.out} ({n} bytes)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
