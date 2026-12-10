"""Texture: rotation-invariant uniform local binary patterns (Ojala et al.), ten numbers per region."""

import numpy as np

BINS = 10
_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def _uniform_table() -> np.ndarray:
    table = np.full(256, 9, np.uint8)  # 9 = "not uniform"
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[i - 1] for i in range(8)) <= 2:
            table[code] = sum(bits)
    return table


_TABLE = _uniform_table()


def lbp(gray: np.ndarray) -> np.ndarray:
    """Pattern index (0-9) of every pixel."""
    padded = np.pad(gray.astype(np.int16), 1, mode="edge")
    centre = padded[1:-1, 1:-1]
    code = np.zeros(gray.shape, np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        neighbour = padded[1 + dy : padded.shape[0] - 1 + dy, 1 + dx : padded.shape[1] - 1 + dx]
        code |= ((neighbour >= centre + 2).astype(np.uint8)) << bit  # +2 grey levels: ignore sensor noise
    return _TABLE[code]


def histogram(codes: np.ndarray) -> np.ndarray:
    counts = np.bincount(codes.ravel(), minlength=BINS).astype(np.float32)
    return counts / max(float(counts.sum()), 1.0)


def similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bhattacharyya overlap, 1 = same texture. Works row by row."""
    return np.sqrt(a * b).sum(axis=-1)
