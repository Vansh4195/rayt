"""PNG round-trip tests -- correctness proven WITHOUT Pillow.

We decode our own file with stdlib ``zlib`` only: pull the IDAT chunk, verify
its CRC, decompress, strip the per-scanline filter bytes, and assert the pixels
match the source array. If Pillow happens to be installed it is used as an extra
(never required) assertion.
"""

import struct
import zlib

import numpy as np
import pytest

from rayt.png import write_png, encode_png

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _iter_chunks(data):
    assert data[:8] == _SIGNATURE
    i = 8
    while i < len(data):
        (length,) = struct.unpack(">I", data[i:i + 4])
        tag = data[i + 4:i + 8]
        payload = data[i + 8:i + 8 + length]
        (crc,) = struct.unpack(">I", data[i + 8 + length:i + 12 + length])
        assert crc == (zlib.crc32(tag + payload) & 0xFFFFFFFF), f"bad CRC for {tag}"
        yield tag, payload
        i += 12 + length


def _decode_png(data):
    """Decode a filter-0 truecolor PNG into an (H, W, 3) uint8 array."""
    chunks = dict(_iter_chunks(data))
    w, h, bit_depth, color_type, *_ = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert bit_depth == 8 and color_type == 2
    raw = zlib.decompress(chunks[b"IDAT"])
    stride = 1 + w * 3
    rows = []
    for r in range(h):
        line = raw[r * stride:(r + 1) * stride]
        assert line[0] == 0, "expected filter type 0"
        rows.append(np.frombuffer(line[1:], dtype=np.uint8).reshape(w, 3))
    return np.stack(rows, axis=0)


def _make_gradient(h=2, w=2):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            img[r, c] = (
                (r * 37) % 256,
                (c * 53) % 256,
                ((r + c) * 29) % 256,
            )
    return img


def test_roundtrip_small_gradient():
    img = _make_gradient(2, 2)
    data = encode_png(img)
    assert data[:8] == _SIGNATURE
    decoded = _decode_png(data)
    np.testing.assert_array_equal(decoded, img)


def test_roundtrip_larger_image():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(17, 23, 3), dtype=np.uint8)
    decoded = _decode_png(encode_png(img))
    np.testing.assert_array_equal(decoded, img)


def test_write_png_file(tmp_path):
    img = _make_gradient(4, 5)
    p = tmp_path / "x.png"
    n = write_png(p, img)
    assert p.exists()
    assert n == p.stat().st_size
    assert n > 8
    decoded = _decode_png(p.read_bytes())
    np.testing.assert_array_equal(decoded, img)


def test_chunk_order_and_terminator():
    img = _make_gradient(3, 3)
    tags = [tag for tag, _ in _iter_chunks(encode_png(img))]
    assert tags[0] == b"IHDR"
    assert tags[-1] == b"IEND"
    assert b"IDAT" in tags


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        encode_png(np.zeros((2, 2), dtype=np.uint8))  # no channel axis
    with pytest.raises(ValueError):
        encode_png(np.zeros((2, 2, 3), dtype=np.float64))  # wrong dtype


def test_optional_pillow_agreement(tmp_path):
    PIL = pytest.importorskip("PIL.Image")  # skipped if Pillow absent
    img = _make_gradient(6, 8)
    p = tmp_path / "p.png"
    write_png(p, img)
    with PIL.open(p) as im:
        arr = np.asarray(im.convert("RGB"))
    np.testing.assert_array_equal(arr, img)
