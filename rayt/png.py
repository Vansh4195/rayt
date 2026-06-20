"""Hand-rolled PNG encoder -- stdlib ``zlib`` only, no Pillow.

A PNG file is an 8-byte signature followed by a sequence of chunks. Each chunk
is ``length (uint32 BE) + type (4 bytes) + data + CRC32 (uint32 BE)``. We emit
the minimal viable set: ``IHDR`` (header), ``IDAT`` (compressed pixel data) and
``IEND`` (terminator).

Pixel data is stored as scanlines, each prefixed with a filter-type byte. We
use filter type 0 (None) for every row -- it keeps the encoder tiny and
trivially correct -- then ``zlib.compress`` the concatenation of all rows. The
result is a real, valid, viewable truecolor (8-bit RGB) PNG.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

__all__ = ["write_png", "encode_png"]

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(tag: bytes, data: bytes) -> bytes:
    """Assemble one PNG chunk with its CRC."""
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def encode_png(img: np.ndarray, level: int = 6) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 array into PNG bytes."""
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got dtype {img.dtype}")

    h, w, _ = img.shape
    if h < 1 or w < 1:
        # PNG IHDR requires width and height >= 1; a zero-dimension file is
        # rejected by conforming decoders.
        raise ValueError(f"image dimensions must be >= 1, got {w}x{h}")

    # Each scanline: one 0x00 filter byte, then w*3 RGB bytes.
    raw = np.zeros((h, 1 + w * 3), dtype=np.uint8)
    raw[:, 1:] = img.reshape(h, w * 3)
    comp = zlib.compress(raw.tobytes(), level)

    out = bytearray(_SIGNATURE)
    # IHDR: width, height, bit depth=8, color type=2 (truecolor RGB),
    # compression=0, filter=0, interlace=0.
    out += _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    out += _chunk(b"IDAT", comp)
    out += _chunk(b"IEND", b"")
    return bytes(out)


def write_png(path, img: np.ndarray, level: int = 6) -> int:
    """Encode ``img`` and write it to ``path``. Returns the byte count."""
    data = encode_png(img, level=level)
    Path(path).write_bytes(data)
    return len(data)
