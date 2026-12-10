"""Colour: turn an image into one "how much does this pixel look like product k" map per product.

A product is a smoothed 3-D Lab histogram. A histogram says which colours the product *has*; what matters is which
of them the background does *not* have, so each product competes against the other products and against a background
model read off the scene itself (Swain & Ballard's ratio histogram, with Bayes' rule on top). The result is a small
table, so scoring a pixel is a single memory read.
"""

import cv2
import numpy as np

L_BITS, AB_BITS = 4, 5  # 16 lightness levels x 32 x 32 chroma levels = 16,384 colours
SHAPE = (1 << L_BITS, 1 << AB_BITS, 1 << AB_BITS)
CELLS = SHAPE[0] * SHAPE[1] * SHAPE[2]
UNSEEN = (
    0.02 / CELLS
)  # background mass on colours never seen anywhere, so that they read as "not the product"


def quantise(lab: np.ndarray) -> np.ndarray:
    """Map each Lab pixel to the index of its colour cell."""
    lightness, a, b = (lab[..., i].astype(np.int32) for i in range(3))
    return (
        (lightness >> (8 - L_BITS)) << (2 * AB_BITS) | (a >> (8 - AB_BITS)) << AB_BITS | (b >> (8 - AB_BITS))
    )


def histogram(cells: np.ndarray, smooth: bool = True) -> np.ndarray:
    """Normalised colour histogram, blurred so that one example also covers the shades next to its own."""
    counts = np.bincount(cells.ravel(), minlength=CELLS).astype(np.float32).reshape(SHAPE)
    if smooth:
        chroma = np.stack([cv2.GaussianBlur(plane, (0, 0), 1.0) for plane in counts])
        # Lightness is blurred hardest: shading changes it most and it identifies the product least.
        counts = _blur_rows(chroma.reshape(SHAPE[0], -1))
    return (counts / max(float(counts.sum()), 1e-9)).ravel()


def _blur_rows(flat: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    reach = np.arange(-4, 5)
    kernel = np.exp(-0.5 * (reach / sigma) ** 2).astype(np.float32)
    return cv2.sepFilter2D(
        flat, -1, np.ones(1, np.float32), kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE
    )


def likelihood_tables(products: list[np.ndarray], cells: np.ndarray) -> np.ndarray:
    """One colour -> P(product) table per product, for this scene."""
    models = np.stack(products)
    scene = histogram(cells)
    # First guess at the background: every pixel whose colour the scene has more of than any product does.
    best = (models / (models + scene + UNSEEN)).max(axis=0)
    background = cells[best[cells] < 0.5]
    behind = histogram(background) if background.size > 0.02 * cells.size else scene
    return models / (models.sum(axis=0) + behind + UNSEEN)


def likelihood_maps(tables: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Per-product likelihood images, with small holes (glare, stalks, labels) closed."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maps = [cv2.GaussianBlur(table[cells].astype(np.float32), (0, 0), 1.0) for table in tables]
    return np.stack([cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel) for m in maps])
