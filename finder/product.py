"""Enrolment: one box around one example becomes everything the search needs to know about a product."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import colour, texture

Box = tuple[float, float, float, float]  # x, y, width, height


@dataclass
class Product:
    """A product's description. Points are in units of the example's box: the box spans -0.5 to 0.5."""

    name: str
    size: tuple[float, float]  # example box, as a fraction of the image's longest side
    colour: np.ndarray  # Lab histogram
    texture: np.ndarray  # LBP histogram
    inside: np.ndarray  # (n, 2) points covering the silhouette
    ring: np.ndarray  # (n, 2) points just outside it
    outline: np.ndarray  # (n, 4) boundary points and their outward normals
    elongation: float  # long axis / short axis of the silhouette

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> "Product":
        with np.load(path) as data:
            fields = {key: data[key] for key in data.files}
        fields["name"] = str(fields["name"])
        fields["size"] = tuple(float(v) for v in fields["size"])
        fields["elongation"] = float(fields["elongation"])
        return cls(**fields)


def enrol(name: str, image: np.ndarray, box: Box) -> Product:
    """Learn a product from one box drawn on one image (BGR)."""
    x, y, w, h = (round(v) for v in box)
    height, width = image.shape[:2]
    if w < 12 or h < 12 or x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(f"{name}: box {(x, y, w, h)} is too small or outside the {width}x{height} image")
    mask = silhouette(image, (x, y, w, h))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    core = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=max(1, min(w, h) // 40))
    cells = colour.quantise(lab[core > 0][None])
    codes = texture.lbp(lab[..., 0])
    inside, ring, outline, elongation = describe_shape(mask, (x, y, w, h))
    side = max(height, width)
    return Product(
        name=name,
        size=(w / side, h / side),
        colour=colour.histogram(cells),
        texture=texture.histogram(codes[core > 0]),
        inside=inside,
        ring=ring,
        outline=outline,
        elongation=elongation,
    )


def silhouette(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Cut the example out of its box with GrabCut; fall back to an ellipse when the cut is implausible."""
    x, y, w, h = box
    margin = max(8, int(0.35 * max(w, h)))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    crop = image[y0 : y + h + margin, x0 : x + w + margin]
    seed = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
    cv2.rectangle(seed, (x - x0, y - y0), (x - x0 + w - 1, y - y0 + h - 1), cv2.GC_PR_FGD, -1)
    ellipse = np.zeros_like(seed)
    cv2.ellipse(ellipse, ((x - x0 + w / 2, y - y0 + h / 2), (w, h), 0), 1, -1)
    # The box's corners are nearly always background and its middle is nearly always product.
    seed[(seed == cv2.GC_PR_FGD) & (ellipse == 0)] = cv2.GC_PR_BGD
    cv2.ellipse(seed, ((x - x0 + w / 2, y - y0 + h / 2), (w * 0.5, h * 0.5), 0), cv2.GC_FGD, -1)
    cv2.setRNGSeed(0)
    cv2.grabCut(crop, seed, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    cut = np.where((seed == cv2.GC_FGD) | (seed == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    cut = cv2.morphologyEx(cut, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(cut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    clean = np.zeros_like(cut)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(biggest)
        solid = cv2.contourArea(biggest) / max(cv2.contourArea(hull), 1)
        cv2.drawContours(clean, [hull if solid > 0.88 else biggest], -1, 255, -1)
    share = np.count_nonzero(clean) / (w * h)
    if not 0.45 <= share <= 1.0:
        clean = ellipse * 255
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = clean
    return mask


def describe_shape(mask: np.ndarray, box: tuple[int, int, int, int]):
    """Sample the silhouette as points: inside, just outside, and along the boundary."""
    x, y, w, h = box
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    unit = (contour - (x + w / 2 - 0.5, y + h / 2 - 0.5)) / (w, h)

    points = _resample(unit, 48)
    # Smooth before differentiating: pixel staircase is not shape.
    points = np.stack([_ring_blur(points[:, i]) for i in (0, 1)], axis=1)
    pixels = points * (w, h)
    tangent = np.roll(pixels, -1, axis=0) - np.roll(pixels, 1, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    centre = pixels.mean(axis=0)
    if np.mean(np.sum(normal * (pixels - centre), axis=1)) < 0:
        normal = -normal
    outline = np.concatenate([points, normal], axis=1).astype(np.float32)

    reach = min(w, h)
    ring = np.concatenate([(pixels + normal * reach * d) / (w, h) for d in (0.09, 0.17)])[::2].astype(
        np.float32
    )

    ticks = np.linspace(-0.5, 0.5, 14)
    grid = np.stack(np.meshgrid(ticks, ticks), axis=-1).reshape(-1, 2).astype(np.float32)
    shape = (points * 0.9).astype(np.float32).reshape(-1, 1, 2)
    inside = np.array(
        [p for p in grid if cv2.pointPolygonTest(shape, (float(p[0]), float(p[1])), False) >= 0]
    )

    (_, axes, _) = cv2.fitEllipse(pixels.astype(np.float32))
    return inside.astype(np.float32), ring, outline, float(max(axes) / max(min(axes), 1e-6))


def _resample(points: np.ndarray, count: int) -> np.ndarray:
    closed = np.vstack([points, points[:1]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    wanted = np.linspace(0, along[-1], count, endpoint=False)
    return np.stack([np.interp(wanted, along, closed[:, i]) for i in (0, 1)], axis=1)


def _ring_blur(values: np.ndarray) -> np.ndarray:
    return (
        np.roll(values, 2)
        + 2 * np.roll(values, 1)
        + 3 * values
        + 2 * np.roll(values, -1)
        + np.roll(values, -2)
    ) / 9
