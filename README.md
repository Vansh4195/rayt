# rayt

**A from-scratch, vectorized ray tracer in pure Python + NumPy.** Zero
render-path dependencies beyond NumPy; the PNG is written by hand with the
standard-library `zlib` — **no Pillow.**

rayt is a port of the *Ray Tracing in One Weekend* algorithm set, re-architected
for NumPy SIMD. Instead of one Python loop per pixel per sample per bounce
(minutes-to-hours for any real image), rayt traces **every active ray at once as
an array** and peels rays off the batch as they terminate. That single decision
is what turns a toy into something that renders the classic spheres scene in
seconds-to-low-minutes on a laptop.

<p align="center">
  <img src="out.png" alt="The classic spheres scene rendered by rayt" width="640">
</p>

---

## Quickstart

```bash
git clone https://github.com/Vansh4195/rayt
cd rayt
python -m pip install -r requirements.txt   # numpy (+ pytest for the tests)

# Render the hero image:
python examples/render_demo.py              # -> out.png

# Or use the CLI:
python -m rayt.cli --scene book --width 400 --samples 64 --out out.png
```

Install as a package (gives you the `rayt` console script):

```bash
python -m pip install .
rayt --scene book --width 600 --samples 128 --out cover.png
```

---

## Library API

```python
import numpy as np
from rayt import vec, Camera, Sphere, Plane, World
from rayt import Lambertian, Metal, Dielectric
from rayt import render, write_png

world = World([
    Plane(point=vec(0, 0, 0), normal=vec(0, 1, 0),
          material=Lambertian(albedo=vec(0.5, 0.5, 0.5))),
    Sphere(center=vec( 0, 1, 0), radius=1.0, material=Dielectric(ior=1.5)),
    Sphere(center=vec(-4, 1, 0), radius=1.0, material=Lambertian(albedo=vec(0.4, 0.2, 0.1))),
    Sphere(center=vec( 4, 1, 0), radius=1.0, material=Metal(albedo=vec(0.7, 0.6, 0.5), fuzz=0.0)),
])

cam = Camera(
    look_from=vec(13, 2, 3), look_at=vec(0, 0, 0), vup=vec(0, 1, 0),
    vfov_deg=20, aspect=16 / 9, aperture=0.1, focus_dist=10.0,
)

img = render(world, cam, width=400, samples=64, max_depth=50, seed=0)  # (H, W, 3) uint8
write_png("out.png", img)                                             # bytes via zlib, no Pillow
```

`render` derives `height = round(width / cam.aspect)`. `seed` makes every run
byte-reproducible.

---

## Features

- **vec3 math core** — not a class. Every quantity is a NumPy array whose last
  axis is the component axis, so the *same code* operates on one vector `(3,)` or
  a million `(N, 3)`. `dot` reduces via `einsum`; no Python per-element dispatch.
- **Rays, spheres, and a ground plane** — batched, analytic intersection. The
  world's closest-hit is an `O(objects)` Python loop that runs the full-batch
  test per object and keeps the minimum `t` per ray.
- **Lambertian / Metal / Dielectric materials** — fully vectorized `scatter`,
  dispatched by integer material id over masks (no per-ray `isinstance`).
- **Recursive reflection & refraction** — Snell's law with per-ray total
  internal reflection and the Schlick reflectance approximation for glass.
- **Antialiasing** — multi-sample with sub-pixel jitter.
- **Positionable camera with depth of field** — thin-lens model; `aperture=0`
  is a pinhole, `focus_dist` sets the sharp plane (the signature bokeh).
- **Hand-rolled PNG output** — `IHDR`/`IDAT`/`IEND` chunks, CRC32, filter-0
  scanlines, `zlib.compress`. A real, valid, viewable file with no image library.

---

## The standout engineering choice: batch peeling

A naive tracer recurses `ray_color(ray, depth)` per pixel — at 400×225×64 spp ×
50 bounces that is ~10⁹ Python-level ray-ops, i.e. tens of minutes. rayt instead
traces the entire frame's rays as one giant batch and bounces them together,
accumulating color multiplicatively:

```text
for each sample:
    build primary rays for the WHOLE frame (thin-lens DOF baked in)
    for each bounce up to max_depth:
        world.hit(active_rays)            # ONE closest-hit for the whole frame
        add sky color for rays that missed (weighted by throughput)
        scatter the rest per material id  # 3 vectorized calls, one per material
        keep only rays that scattered ok  # the batch SHRINKS each bounce
```

Total work ≈ the sum of *surviving* ray counts across bounces — far less than
`N × max_depth`. Peak memory is one frame of rays (`samples` is looped, not
materialized), so 400×225×64 needs only ~90k rays resident at a time.

---

## Performance

Measured single-threaded on a laptop (Python 3.14, NumPy 2.4.6). The
`three`-ball scene is 4 objects; `book` is the ~480-sphere cover scene with no
acceleration structure (an `O(objects)` Python loop per bounce — see *Limits*).

| Scene  | Resolution | Samples | Max depth | Time    |
|--------|------------|---------|-----------|---------|
| three  | 200×112    | 16      | 16        | ~0.35 s |
| three  | 400×225    | 32      | 50        | ~2.7 s  |
| book   | 400×225    | 64      | 50        | ~6.7 min (`out.png` above) |

The book scene is dominated by intersecting ~480 spheres against the whole ray
batch every bounce; a BVH (a planned PR) collapses that to roughly `O(log n)`.

---

## Tests

```bash
python -m pytest -q
```

- `test_vec.py` — reflect/refract/normalize identities, broadcasting on `(3,)`
  and `(N, 3)`.
- `test_png.py` — **round-trips our PNG with stdlib `zlib` only** (decompress
  IDAT, verify CRC, strip filter bytes, compare pixels). Pillow, if present, is
  used only as a redundant extra assertion — never required.
- `test_hit.py` — analytically known ray↔sphere and ray↔plane intersections,
  front/back-face correctness, closest-hit selection.
- `test_render_smoke.py` — a 32×18, 2-spp end-to-end render that asserts a valid,
  non-blank PNG and deterministic output, in well under a second.

---

## Project layout

```
rayt/
├── rayt/
│   ├── vmath.py      # vec3 math core (free functions over the last axis)
│   ├── ray.py        # batched ray container
│   ├── hittable.py   # Sphere, Plane, World (batched closest-hit)
│   ├── materials.py  # Lambertian / Metal / Dielectric (vectorized scatter)
│   ├── camera.py     # positionable camera + thin-lens depth of field
│   ├── render.py     # the batch-peeling path tracer + tonemap
│   ├── png.py        # hand-rolled PNG encoder (zlib only)
│   ├── scenes.py     # build_three_ball(), build_book_cover()
│   └── cli.py        # argument parsing -> render -> write_png
├── examples/render_demo.py
└── tests/
```

The dependency graph is a DAG with `render` at the apex: `vmath`/`ray` are pure
data, `hittable` knows geometry but not shading, `materials` knows shading but
not the loop, and `render` is the only place that touches both. `png` and
`scenes` are leaves. Any module is unit-testable in isolation.

---

## Notes & limits (documented, not hidden)

- `float64` throughout for numerical headroom; cast to `uint8` only at tonemap.
- `t_min = 1e-3` shadow-acne epsilon; misses are guarded against NaN.
- No BVH — `build_book_cover`'s ~480 spheres are an `O(objects)` Python loop per
  bounce, which is fine at this scale. The natural next PRs: a BVH/grid
  accelerator, Paeth (filter 4) PNG rows for ~2× smaller files, and a `float32`
  mode for ~2× speed/RAM.

---

## License

MIT © Vansh Singh. See [LICENSE](LICENSE).
