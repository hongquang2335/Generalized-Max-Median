"""Tiny image I/O helpers using the portable graymap format."""

from __future__ import annotations

from pathlib import Path
import struct
import zlib

import numpy as np


def save_pgm(path: str | Path, image: np.ndarray) -> None:
    """Save a grayscale uint8 image as binary PGM (P5)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    header = f"P5\n{arr.shape[1]} {arr.shape[0]}\n255\n".encode("ascii")
    path.write_bytes(header + arr.tobytes())


def png_bytes(image: np.ndarray) -> bytes:
    """Return a grayscale image encoded as PNG bytes."""
    arr = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    height, width = arr.shape

    def chunk(name: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + arr[row].tobytes() for row in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR",
        struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0),
    ) + chunk(b"IDAT", zlib.compress(raw, level=9)) + chunk(b"IEND", b"")


def save_png(path: str | Path, image: np.ndarray) -> None:
    """Save a grayscale uint8 image as PNG without external dependencies."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(image))


def load_pgm(path: str | Path) -> np.ndarray:
    """Load a binary PGM (P5) image."""
    data = Path(path).read_bytes()
    tokens = []
    idx = 0
    while len(tokens) < 4:
        while data[idx:idx + 1].isspace():
            idx += 1
        if data[idx:idx + 1] == b"#":
            while data[idx:idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx:idx + 1].isspace():
            idx += 1
        tokens.append(data[start:idx])
    magic, width, height, maxval = tokens
    if magic != b"P5" or int(maxval) != 255:
        raise ValueError("Only binary P5 PGM with max value 255 is supported")
    while data[idx:idx + 1].isspace():
        idx += 1
    arr = np.frombuffer(data[idx:], dtype=np.uint8, count=int(width) * int(height))
    return arr.reshape((int(height), int(width)))
