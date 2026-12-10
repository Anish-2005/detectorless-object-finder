"""Synthetic scenes with known answers: shaded, glossy, noisy objects on a lit background."""

import cv2
import numpy as np

LOOKS = {
    "apple": ((38, 28, 178), 0.97),
    "orange": ((20, 128, 238), 1.0),
    "carton": ((168, 96, 40), 1.8),
}  # BGR, height/width


def draw(objects, size=(900, 1200), background=(205, 212, 216), seed=0, noise=4.0, light=0.12):
    """``objects``: (name, centre x, centre y, width[, angle]). Later ones are drawn on top. Returns a BGR image."""
    rng = np.random.default_rng(seed)
    h, w = size
    canvas = np.ones((h, w, 3), np.float32) * background
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6)
    canvas += (grain / grain.std() * 3)[..., None]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for name, cx, cy, width, *rest in objects:
        tone, aspect = LOOKS[name]
        angle = np.deg2rad(rest[0] if rest else 0)
        u = ((xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)) / (width / 2)
        v = (-(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)) / (width * aspect / 2)
        power = 6 if name == "carton" else 2
        r = (np.abs(u) ** power + np.abs(v) ** power) ** (1 / power)
        shadow = np.clip(1.25 - np.hypot(u - 0.15, v - 0.25), 0, 0.25)[..., None]
        canvas *= 1 - shadow
        shade = np.clip(1.05 - 0.45 * r**3 - 0.12 * (u + v), 0.2, 1.2)
        body = np.array(tone, np.float32)[None, None] * shade[..., None]
        body += rng.normal(0, 9 if name == "orange" else 3, (h, w, 1))
        glare = np.exp(-((u + 0.35) ** 2 + (v + 0.4) ** 2) / 0.015)[..., None] if name != "carton" else 0
        body = body * (1 - 0.75 * glare) + 255 * 0.75 * glare
        alpha = np.clip((1 - r) * width / 2 + 0.5, 0, 1)[..., None]
        canvas = canvas * (1 - alpha) + body * alpha
    canvas *= (1 + light * (xx / w - 0.5))[..., None]
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.8) + rng.normal(0, noise, (h, w, 3))
    return np.clip(canvas, 0, 255).astype(np.uint8)


def box_of(obj):
    name, cx, cy, width, *_ = obj
    height = width * LOOKS[name][1]
    return (cx - width / 2, cy - height / 2, width, height)
