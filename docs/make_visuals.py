"""Draw the README's pictures from a real run, so that they cannot drift from what the code does.

    python docs/make_visuals.py

Needs Chrome or Edge, for the text. Writes docs/images/.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finder import enrol, find
from finder.__main__ import read_image
from finder.render import heat

OUT = ROOT / "docs" / "images"
PHOTO = ROOT / "images" / "fruit.jpg"
BOXES = {"apple": (201, 474, 164, 153), "orange": (634, 418, 199, 198)}
TONES = {"apple": "#D6383E", "orange": "#F58C12"}  # the colours finder/render.py uses, so all pictures agree
PILE = (28, 322, 432, 316)  # x, y, w, h: the apples, followed through every step
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "line": "#d1d9e0", "card": "#ffffff", "bar": "#257de0"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "line": "#3d444d", "card": "#ffffff", "bar": "#338ced"},
}  # fmt: skip
BROWSERS = (
    "chrome",
    "google-chrome",
    "chromium",
    "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)


def bgr(tone: str) -> tuple[int, int, int]:
    return tuple(int(tone[i : i + 2], 16) for i in (5, 3, 1))


def save(name: str, image: np.ndarray) -> None:
    cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 90])[1].tofile(OUT / name)


def rounded(image: np.ndarray, radius: int) -> np.ndarray:
    h, w = image.shape[:2]
    mask = np.zeros((h * 2, w * 2), np.uint8)
    r = radius * 2
    cv2.rectangle(mask, (r, 0), (w * 2 - r - 1, h * 2), 255, -1)
    cv2.rectangle(mask, (0, r), (w * 2, h * 2 - r - 1), 255, -1)
    for corner in ((r, r), (w * 2 - r - 1, r), (r, h * 2 - r - 1), (w * 2 - r - 1, h * 2 - r - 1)):
        cv2.circle(mask, corner, r, 255, -1)
    return np.dstack([image, cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)])


def steps(photo: np.ndarray, result) -> None:
    """Five thumbnails of the same pile of apples, one per step of the method."""
    x, y, w, h = PILE
    zoom, tone = 2, bgr(TONES["apple"])
    size = (photo.shape[1], photo.shape[0])

    def crop(full: np.ndarray) -> np.ndarray:
        return cv2.resize(full[y : y + h, x : x + w], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

    def points(shape) -> np.ndarray:
        return np.rint((np.asarray(shape, np.float64) - (x, y)) * zoom).astype(np.int32)

    clear = crop(photo)
    faded = cv2.addWeighted(clear, 0.5, np.full_like(clear, 255), 0.5, 0)

    learn = faded.copy()
    bx, by, bw, bh = BOXES["apple"]
    (x0, y0), (x1, y1) = points([(bx, by), (bx + bw, by + bh)])
    learn[y0:y1, x0:x1] = clear[y0:y1, x0:x1]
    cv2.rectangle(learn, (x0, y0), (x1, y1), tone, 6, cv2.LINE_AA)

    search = faded.copy()
    for name, shape in result.tried:
        if name == "apple":
            cv2.polylines(search, [points(shape)], True, tone, 2, cv2.LINE_AA)

    apart = clear.copy()
    for f in result.found:
        if f.name == "apple":
            cv2.polylines(apart, [points(f.contour)], True, (255, 255, 255), 12, cv2.LINE_AA)
            cv2.polylines(apart, [points(f.contour)], True, tone, 6, cv2.LINE_AA)

    pictures = (learn, crop(heat(result.maps[0], size)), search, crop(heat(result.edges, size)), apart)
    for i, picture in enumerate(pictures, 1):
        save(f"step-{i}.webp", rounded(picture, 28))


def hero(result, theme: dict) -> str:
    """Two examples on the left, everything they found on the right."""
    top, height = 250, 400  # the part of the photo that has fruit in it
    marks, seen = [], {}
    for f in result.found:
        seen[f.name] = seen.get(f.name, 0) + 1
        path = " ".join(f"{px},{py - top}" for px, py in f.contour)
        cx, cy = f.contour.mean(axis=0)
        text = f"{f.name} {seen[f.name]}"
        wide = 19 + 10.6 * len(text)
        marks.append(
            f'<polygon points="{path}" fill="none" stroke="#fff" stroke-width="9" stroke-linejoin="round"/>'
            f'<polygon points="{path}" fill="none" stroke="{TONES[f.name]}" stroke-width="5" stroke-linejoin="round"/>'
        )
        marks.append(
            f'<g class="tag" transform="translate({cx:.0f} {cy - top:.0f})"><rect x="{-wide / 2:.0f}" y="-16" '
            f'width="{wide:.0f}" height="32" rx="16" fill="{TONES[f.name]}"/><text y="7">{text}</text></g>'
        )
    marks.sort(key=lambda mark: "tag" in mark)  # every label above every outline
    examples = "".join(
        f'<div class="pick" style="background:url({PHOTO.as_uri()}) {-x * 0.66:.0f}px {-y * 0.66:.0f}px / 660px;'
        f'width:{w * 0.66:.0f}px;height:{h * 0.66:.0f}px;border-color:{TONES[name]}"></div>'
        for name, (x, y, w, h) in BOXES.items()
    )
    return f"""
    <style>
      .hero {{ display:grid; grid-template-columns:190px 40px 1fr; align-items:center; gap:14px; width:1000px }}
      h2 {{ margin:0 0 12px; font-size:20px; font-weight:600 }}
      .side {{ align-self:stretch; display:flex; flex-direction:column }}
      .card {{ flex:1; background:{theme["card"]}; border:1px solid {theme["line"]}; border-radius:14px; overflow:hidden }}
      .picks {{ display:flex; flex-direction:column; align-items:center; justify-content:center; gap:20px }}
      .pick {{ border:4px solid; border-radius:10px; box-sizing:content-box }}
      svg {{ display:block; width:100% }}
      .tag text {{ font:600 20px {FONT}; fill:#fff; text-anchor:middle }}
    </style>
    <div class="hero">
      <div class="side"><h2>Show it two</h2><div class="card picks">{examples}</div></div>
      <svg viewBox="0 0 40 24" style="margin-top:32px"><path d="M1 12h35M26 3l10 9-10 9" fill="none"
        stroke="{theme["muted"]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <div class="side"><h2>It finds the rest</h2><div class="card"><svg viewBox="0 0 1000 {height}">
        <image href="{PHOTO.as_uri()}" y="{-top}" width="1000" height="667"/>{"".join(marks)}</svg></div></div>
    </div>"""


def funnel(result, theme: dict) -> str:
    """How few windows reach the expensive tests. Linear scale: the vanishing bars are the point."""
    total = {
        stage: sum(f[stage] for f in result.funnel.values())
        for stage in ("searched", "stage1", "stage2", "stage3")
    }
    rows = (
        ("Every position and size", total["searched"]),
        ("Roughly the right colour", total["stage1"]),
        ("Right colour inside, not outside", total["stage2"]),
        ("Best fits, tested on edges and texture", total["stage3"]),
        ("Accepted as fruit", len(result.found)),
    )
    bars = "".join(
        f'<div class="name">{name}</div><div class="lane"><div class="bar" style="width:{max(2, 560 * n / rows[0][1]):.1f}px">'
        f"</div><b>{n:,}</b></div>"
        for name, n in rows
    )
    return f"""
    <style>
      h2 {{ margin:0 0 18px; font-size:21px; font-weight:600 }}
      .chart {{ display:grid; grid-template-columns:auto 1fr; gap:13px 18px; align-items:center; width:1000px; font-size:19px }}
      .name {{ color:{theme["muted"]}; white-space:nowrap }}
      .lane {{ display:flex; align-items:center; gap:10px; height:24px; border-left:1px solid {theme["line"]} }}
      .bar {{ height:24px; background:{theme["bar"]}; border-radius:0 4px 4px 0 }}
      b {{ font-weight:600; font-variant-numeric:tabular-nums }}
    </style>
    <h2>Windows still in the running after each test</h2><div class="chart">{bars}</div>"""


FONT = "'Segoe UI Variable Text','Segoe UI',system-ui,-apple-system,'Noto Sans',Helvetica,Arial,sans-serif"


def screenshot(name: str, body: str, theme: dict, height: int) -> None:
    browser = next((b for b in map(shutil.which, BROWSERS) if b), None)
    if not browser:
        raise SystemExit("needs Chrome or Edge to draw text")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page, shot = Path(folder) / "page.html", Path(folder) / "shot.png"
        page.write_text(
            f'<!doctype html><meta charset="utf-8"><style>*{{box-sizing:border-box}}'
            f"body{{margin:0;padding:2px;font-family:{FONT};color:{theme['ink']}}}</style>{body}",
            encoding="utf-8",
        )
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--default-background-color=00000000",  # transparent, so it sits on GitHub's own background
                f"--user-data-dir={Path(folder) / 'profile'}",
                f"--window-size=1004,{height}",
                f"--screenshot={shot}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=90,
        )
        save(name, cv2.imdecode(np.fromfile(shot, np.uint8), cv2.IMREAD_UNCHANGED))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    photo = read_image(PHOTO)
    result = find(photo, [enrol(name, photo, box) for name, box in BOXES.items()])
    steps(photo, result)
    for theme, colours in THEMES.items():
        screenshot(f"hero-{theme}.webp", hero(result, colours), colours, 345)
        screenshot(f"funnel-{theme}.webp", funnel(result, colours), colours, 238)
    for path in sorted(OUT.glob("*.webp")):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
