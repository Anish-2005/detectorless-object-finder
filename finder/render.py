"""Pictures: the labelled result, and a one-page explanation of how it was reached."""

import cv2
import numpy as np

PALETTE = (
    (62, 56, 214),
    (18, 140, 245),
    (176, 122, 32),
    (96, 160, 46),
    (170, 72, 148),
)  # BGR, one per product
INK, PAPER, MUTED = (40, 34, 30), (250, 250, 250), (130, 124, 118)
FONT = cv2.FONT_HERSHEY_DUPLEX


def colours(names: list[str]) -> dict[str, tuple[int, int, int]]:
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}


def labelled(image: np.ndarray, result, names: list[str], banner: bool = True) -> np.ndarray:
    """The photo with every object outlined, boxed, numbered and scored."""
    out = image.copy()
    unit = max(out.shape[:2]) / 1000
    line = max(2, round(3 * unit))
    tones = colours(names)
    tint = out.copy()
    for f in result.found:
        cv2.fillPoly(tint, [f.contour], tones[f.name])
    out = cv2.addWeighted(tint, 0.18, out, 0.82, 0)
    for f in result.found:
        x, y, w, h = f.box
        cv2.polylines(out, [f.contour], True, PAPER, line + max(3, round(2 * unit)) * 2, cv2.LINE_AA)
        cv2.polylines(out, [f.contour], True, tones[f.name], line, cv2.LINE_AA)
        cv2.rectangle(out, (x, y), (x + w, y + h), tones[f.name], max(1, line // 2), cv2.LINE_AA)
    counts: dict[str, int] = {}
    taken: list[tuple[int, int, int, int]] = []
    for f in result.found:
        counts[f.name] = counts.get(f.name, 0) + 1
        _tag(out, f"{f.name} {counts[f.name]}  {f.score:.2f}", f.box, tones[f.name], unit, taken)
    if not banner:
        return out
    bar = np.full((round(54 * unit), out.shape[1], 3), PAPER, np.uint8)
    x, mid = round(18 * unit), bar.shape[0] // 2
    for name in names:
        cv2.circle(bar, (x + round(8 * unit), mid), round(9 * unit), tones[name], -1, cv2.LINE_AA)
        x = _text(
            bar, f"{name}: {counts.get(name, 0)}", (x + round(26 * unit), mid), 0.8 * unit, INK
        ) + round(34 * unit)
    _text(bar, f"total: {len(result.found)}", (x, mid), 0.8 * unit, MUTED)
    return np.vstack([bar, out])


def _text(canvas, text, left_middle, size, tone) -> int:
    thick = max(1, round(1.3 * size))
    (w, h), _ = cv2.getTextSize(text, FONT, size, thick)
    cv2.putText(
        canvas, text, (int(left_middle[0]), int(left_middle[1] + h / 2)), FONT, size, tone, thick, cv2.LINE_AA
    )
    return int(left_middle[0] + w)


def _tag(out, text, box, tone, unit, taken) -> None:
    """A label chip, placed on the object where it covers no other chip."""
    size = 0.56 * unit
    thick = max(1, round(1.3 * size))
    (tw, th), _ = cv2.getTextSize(text, FONT, size, thick)
    pad = round(6 * unit)
    w, h = tw + 2 * pad, th + 2 * pad
    x, y, bw, bh = box
    for cy in (y + bh // 2, y + bh // 4, y + 3 * bh // 4, y, y + bh):
        left = int(np.clip(x + (bw - w) // 2, 0, max(0, out.shape[1] - w)))
        top = int(np.clip(cy - h // 2, 0, out.shape[0] - h))
        if not any(left < a + c and a < left + w and top < b + d and b < top + h for a, b, c, d in taken):
            break
    taken.append((left, top, w, h))
    cv2.rectangle(out, (left, top), (left + w, top + h), tone, -1, cv2.LINE_AA)
    cv2.putText(out, text, (left + pad, top + pad + th), FONT, size, PAPER, thick, cv2.LINE_AA)


def heat(likelihood: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    level = np.clip(likelihood * 255, 0, 255).astype(np.uint8)
    return cv2.resize(cv2.applyColorMap(level, cv2.COLORMAP_INFERNO), size, interpolation=cv2.INTER_LINEAR)


def explained(image, result, names, boxes: dict[str, tuple] | None = None, width: int = 620) -> np.ndarray:
    """Contact sheet: what was shown, what each step saw, what came out."""
    h, w = image.shape[:2]
    size = (width, round(width * h / w))
    tones = colours(names)
    shown = image.copy()
    line = max(3, round(max(h, w) / 260))
    for name, (x, y, bw, bh) in (boxes or {}).items():
        x, y, bw, bh = (round(v) for v in (x, y, bw, bh))
        cv2.rectangle(shown, (x, y), (x + bw, y + bh), PAPER, line * 2, cv2.LINE_AA)
        cv2.rectangle(shown, (x, y), (x + bw, y + bh), tones[name], line, cv2.LINE_AA)
    panels = [
        (
            "1  One example box per product" if boxes else "1  New photo",
            cv2.resize(shown, size, interpolation=cv2.INTER_AREA),
        )
    ]
    for k, name in enumerate(names):
        panels.append((f"{k + 2}  Colour likelihood: {name}", heat(result.maps[k], size)))
    panels.append((f"{len(panels) + 1}  Edges", heat(result.edges, size)))
    windows = cv2.addWeighted(image, 0.45, np.full_like(image, 255), 0.55, 0)
    for name, shape in result.tried:
        cv2.polylines(windows, [shape.astype(np.int32)], True, tones[name], max(1, line // 2), cv2.LINE_AA)
    searched = sum(stages["searched"] for stages in result.funnel.values())
    title = f"{len(panels) + 1}  Search: {searched:,} windows down to {len(result.tried)}"
    panels.append((title, cv2.resize(windows, size, interpolation=cv2.INTER_AREA)))
    n = len(panels) + 1
    panels.append(
        (
            f"{n}  Found and labelled",
            cv2.resize(labelled(image, result, names, False), size, interpolation=cv2.INTER_AREA),
        )
    )
    gap, cap = 18, 44
    cols = 2
    rows = -(-len(panels) // cols)
    sheet = np.full(
        (rows * (size[1] + cap) + (rows + 1) * gap, cols * width + (cols + 1) * gap, 3), PAPER, np.uint8
    )
    for i, (title, panel) in enumerate(panels):
        y = gap + (i // cols) * (size[1] + cap + gap)
        x = gap + (i % cols) * (width + gap)
        _text(sheet, title, (x, y + cap // 2), 0.7, INK)
        sheet[y + cap : y + cap + size[1], x : x + width] = panel
    return sheet
