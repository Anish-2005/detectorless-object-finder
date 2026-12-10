"""Search: slide the product's silhouette over position, size and angle, and reject cheaply before testing dearly."""

from dataclasses import dataclass

import cv2
import numpy as np

from . import texture
from .config import Config
from .product import Product


@dataclass
class Scene:
    """Everything measured once per image, at working resolution."""

    maps: np.ndarray  # (products, h, w) colour likelihood
    gx: np.ndarray  # (h, w) colour gradient, squashed so that its length is 0-1
    gy: np.ndarray
    codes: np.ndarray  # (h, w) texture pattern
    side: int  # longest side, in pixels


def measure(lab: np.ndarray, maps: np.ndarray) -> Scene:
    # The median wipes out glare and pores, which are small, and leaves outlines, which are long.
    blurred = cv2.GaussianBlur(cv2.medianBlur(lab, 5), (0, 0), 1.2).astype(np.float32)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    strength = gx**2 + gy**2
    # Per pixel, keep the Lab channel that changes fastest: two touching fruits may differ in only one of them.
    channel = strength.argmax(axis=2)[..., None]
    gx, gy = (np.take_along_axis(g, channel, 2)[..., 0] for g in (gx, gy))
    length = cv2.magnitude(gx, gy)
    squash = length + max(float(np.percentile(length[::2, ::2], 75)), 20.0)
    codes = texture.lbp(cv2.GaussianBlur(lab[..., 0], (0, 0), 0.6))
    return Scene(maps, gx / squash, gy / squash, codes, max(lab.shape[:2]))


# A window is a row (centre x, centre y, scale, angle in degrees).


def place(
    points: np.ndarray, windows: np.ndarray, size: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates of unit-box points under every window: two (windows, points) arrays."""
    x = points[None, :, 0] * size[0]
    y = points[None, :, 1] * size[1]
    scale = windows[:, 2:3]
    angle = np.deg2rad(windows[:, 3:4])
    c, s = np.cos(angle), np.sin(angle)
    return windows[:, 0:1] + scale * (x * c - y * s), windows[:, 1:2] + scale * (x * s + y * c)


def read(image: np.ndarray, px: np.ndarray, py: np.ndarray, outside: float = 0.0) -> np.ndarray:
    """Sample an image at (possibly off-image) points, nearest pixel."""
    h, w = image.shape
    ix, iy = (px + 0.5).astype(np.int32), (py + 0.5).astype(np.int32)
    values = image.ravel().take(iy * w + ix, mode="clip")
    off = (px < 0) | (px >= w - 0.5) | (py < 0) | (py >= h - 0.5)
    if off.any():
        values[off] = outside
    return values


def colour_cues(scene: Scene, k: int, product: Product, windows: np.ndarray, free: np.ndarray | None = None):
    """(colour, contrast, visible) of each window. ``free`` marks pixels no accepted object explains yet."""
    size = (product.size[0] * scene.side, product.size[1] * scene.side)
    inside = place(product.inside, windows, size)
    ring = place(product.ring, windows, size)
    likelihood, around = read(scene.maps[k], *inside), read(scene.maps[k], *ring)
    if free is None:
        colour = likelihood.mean(axis=1)
        return colour, colour - around.mean(axis=1), np.ones(len(windows))
    # Judge an object on the part of it that can be seen: pixels already owned by a nearer object do not count.
    open_inside, open_ring = read(free, *inside), read(free, *ring)
    visible = open_inside.mean(axis=1)
    colour = (likelihood * open_inside).sum(axis=1) / np.maximum(open_inside.sum(axis=1), 1)
    outside = (around * open_ring).sum(axis=1) / np.maximum(open_ring.sum(axis=1), 1)
    return colour, colour - outside, visible


def boundary_cue(
    scene: Scene, product: Product, windows: np.ndarray, free: np.ndarray | None = None
) -> np.ndarray:
    """How well the outline traces image edges that run the same way (a generalised-Hough style vote).

    The outline has to lie on an edge *and* the skin just inside it has to be quiet. Without the second half, a window
    drawn around two touching fruits scores well, because it is traced by the outside of the pair.
    """
    size = (product.size[0] * scene.side, product.size[1] * scene.side)
    angle = np.deg2rad(windows[:, 3:4])
    nx = product.outline[None, :, 2] * np.cos(angle) - product.outline[None, :, 3] * np.sin(angle)
    ny = product.outline[None, :, 2] * np.sin(angle) + product.outline[None, :, 3] * np.cos(angle)
    reach = np.maximum(0.025 * min(size) * windows[:, 2:3], 1.0)

    def edge(px, py):
        return np.abs(read(scene.gx, px, py) * nx + read(scene.gy, px, py) * ny)

    px, py = place(product.outline[:, :2], windows, size)
    on = edge(px, py)
    for offset in (-1.0, 1.0):
        on = np.maximum(on, edge(px + nx * reach * offset, py + ny * reach * offset))
    # The strongest crease met on the way in from each outline point. Real skin has few; a pair of fruits has one.
    crease = np.zeros_like(on)
    for depth in (0.86, 0.76, 0.66, 0.56):
        inner = place(product.outline[:, :2] * depth, windows, size)
        crease = np.maximum(crease, edge(*inner) if free is None else edge(*inner) * read(free, *inner))
    if free is None:
        seen = np.ones_like(on)
    else:  # where a nearer object covers the outline, there is no edge of this one to find
        seen = read(free, px + nx * reach * 2, py + ny * reach * 2)
        seen = np.maximum(seen, read(free, px - nx * reach * 2, py - ny * reach * 2))
    total = np.maximum(seen.sum(axis=1), 1)
    return np.clip(((on - 0.5 * crease) * seen).sum(axis=1) / total / 0.65, 0, 1)


def texture_cue(scene: Scene, product: Product, windows: np.ndarray) -> np.ndarray:
    size = (product.size[0] * scene.side, product.size[1] * scene.side)
    codes = read(scene.codes, *place(product.inside * 0.9, windows, size)).astype(np.int32)
    rows = np.arange(len(codes))[:, None] * texture.BINS
    hist = np.bincount((codes + rows).ravel(), minlength=len(codes) * texture.BINS).reshape(-1, texture.BINS)
    hist = hist.astype(np.float32) / codes.shape[1]
    return np.clip((texture.similarity(hist, product.texture[None]) - 0.6) / 0.4, 0, 1)


def score(scene: Scene, k: int, product: Product, windows: np.ndarray, cfg: Config, free=None) -> np.ndarray:
    """Match score of each window, 0-1."""
    colour, contrast, visible = colour_cues(scene, k, product, windows, free)
    cues = (
        colour,
        np.clip(contrast, 0, 1),
        boundary_cue(scene, product, windows, free),
        texture_cue(scene, product, windows),
    )
    total = sum(weight * cue for weight, cue in zip(cfg.weights, cues, strict=True))
    return np.where(visible >= cfg.min_visible, total, 0.0)


def candidates(scene: Scene, k: int, product: Product, cfg: Config, free=None) -> tuple[np.ndarray, dict]:
    """Run the cascade. Returns the surviving windows and how many entered and left each stage.

    Given ``free``, look only for objects partly covered by those already found.
    """
    h, w = scene.maps.shape[1:]
    base = (product.size[0] * scene.side, product.size[1] * scene.side)
    integral = cv2.integral(scene.maps[k])
    angles = (0.0,) if product.elongation < cfg.round_below else cfg.angles
    survivors, searched = [], 0
    for scale in cfg.scales:
        step = max(2.0, cfg.stride * min(base) * scale)
        # The innermost 60% square fits inside the silhouette at any angle.
        half = max(2, int(0.3 * min(base) * scale))
        xs, ys = np.arange(half, w - half, step), np.arange(half, h - half, step)
        if not len(xs) or not len(ys):
            continue
        cx, cy = (grid.ravel() for grid in np.meshgrid(xs, ys))
        x0, y0, x1, y1 = (
            (cx - half).astype(int),
            (cy - half).astype(int),
            (cx + half).astype(int),
            (cy + half).astype(int),
        )
        total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        keep = total / ((x1 - x0) * (y1 - y0)) >= cfg.stage1_fill
        searched += len(cx) * len(angles)
        for angle in angles:
            count = int(keep.sum())
            survivors.append(
                np.stack([cx[keep], cy[keep], np.full(count, scale), np.full(count, angle)], axis=1).astype(
                    np.float32
                )
            )
    windows = np.concatenate(survivors) if survivors else np.empty((0, 4))
    funnel = {"searched": searched, "stage1": len(windows)}
    if len(windows):
        colour, contrast, visible = colour_cues(scene, k, product, windows, free)
        keep = (colour >= cfg.stage2_colour) & (visible >= cfg.min_visible)
        # A covered object may show no background at all, so its contrast proves nothing.
        keep &= contrast >= cfg.stage2_contrast if free is None else visible < 0.95
        windows = windows[keep]
    funnel["stage2"] = len(windows)
    if len(windows):
        windows = _peaks(windows, score(scene, k, product, windows, cfg, free), cfg.stage3_keep, base)
        if cfg.refine_rounds:
            windows = polish(scene, k, product, windows, cfg, free)
    funnel["stage3"] = len(windows)
    return windows, funnel


def _peaks(windows: np.ndarray, scores: np.ndarray, keep: int, base: tuple[float, float]) -> np.ndarray:
    """Keep the best windows, dropping ones that all but repeat a better one."""
    windows = windows[np.argsort(-scores)]
    chosen = []
    while len(windows) and len(chosen) < keep:
        top = windows[0]
        chosen.append(top)
        near = np.hypot(windows[:, 0] - top[0], windows[:, 1] - top[1]) < 0.2 * min(base) * top[2]
        alike = np.abs(np.log(windows[:, 2] / top[2])) < 0.15
        windows = windows[~(near & alike & (windows[:, 3] == top[3]))]
    return np.array(chosen)


def _outline_score(scene: Scene, k: int, product: Product, windows: np.ndarray, cfg: Config, free=None):
    """The score without texture, which says what an object is but not where its edges are."""
    colour, contrast, visible = colour_cues(scene, k, product, windows, free)
    cues = (colour, contrast, boundary_cue(scene, product, windows, free))
    total = sum(weight * cue for weight, cue in zip(cfg.weights, cues))
    return np.where(visible >= cfg.min_visible, total, 0.0)


def polish(scene: Scene, k: int, product: Product, windows: np.ndarray, cfg: Config, free=None) -> np.ndarray:
    """Nudge each window's position, size and angle to its local best."""
    base = min(product.size) * scene.side
    for round_ in range(cfg.refine_rounds):
        shift, zoom = 0.06 / (2**round_), 0.06 / (2**round_)
        turns = (0,) if product.elongation < cfg.round_below else (-8 / (2**round_), 0, 8 / (2**round_))
        moves = np.array([(dx, dy, 1 + dz, da) for dx in (-shift, 0, shift) for dy in (-shift, 0, shift)
                          for dz in (-zoom, 0, zoom) for da in turns], np.float32)  # fmt: skip
        trial = np.repeat(windows[:, None], len(moves), axis=1)
        trial[..., 0] += moves[:, 0] * base * windows[:, 2:3]
        trial[..., 1] += moves[:, 1] * base * windows[:, 2:3]
        trial[..., 2] *= moves[:, 2]
        trial[..., 3] += moves[:, 3]
        flat = trial.reshape(-1, 4)
        parts = np.array_split(flat, max(1, len(flat) // 1000))  # small enough to stay in cache
        scores = np.concatenate([_outline_score(scene, k, product, part, cfg, free) for part in parts])
        windows = trial[np.arange(len(windows)), scores.reshape(len(windows), -1).argmax(axis=1)]
    return windows
