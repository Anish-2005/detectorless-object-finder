"""Command line: ``enrol`` a product from one box, then ``find`` it in any photo."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import render
from .pipeline import find
from .product import Product, enrol


def read_image(path: Path) -> np.ndarray:
    # Not cv2.imread: on Windows it cannot open paths with non-ASCII characters.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
    if image is None:
        raise SystemExit(f"cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise SystemExit(f"cannot write image: {path}")
    data.tofile(path)


def parse_example(text: str) -> tuple[str, tuple[float, ...]]:
    name, _, numbers = text.partition("=")
    try:
        box = tuple(float(v) for v in numbers.split(","))
    except ValueError:
        box = ()
    if not name or len(box) != 4:
        raise argparse.ArgumentTypeError(f"expected NAME=X,Y,W,H, got {text!r}")
    return name, box


def draw_box(image: np.ndarray, name: str) -> tuple[float, ...]:
    """Let the operator drag a box on screen."""
    scale = min(1.0, 1100 / max(image.shape[:2]))
    title = f"Drag a box around ONE {name}, then press Enter"
    box = cv2.selectROI(title, cv2.resize(image, None, fx=scale, fy=scale), showCrosshair=False)
    cv2.destroyAllWindows()
    if not box[2] or not box[3]:
        raise SystemExit(f"no box drawn for {name}")
    return tuple(v / scale for v in box)


def cmd_enrol(args) -> None:
    image = read_image(args.image)
    boxes = dict(args.example or [])
    boxes.update({name: draw_box(image, name) for name in args.draw or []})
    if not boxes:
        raise SystemExit("give --example NAME=X,Y,W,H or --draw NAME")
    args.products.mkdir(parents=True, exist_ok=True)
    for name, box in boxes.items():
        path = args.products / f"{name}.npz"
        enrol(name, image, box).save(path)
        print(f"enrolled {name}: {path} ({path.stat().st_size / 1024:.1f} KB)")


def cmd_find(args) -> None:
    image = read_image(args.image)
    boxes = dict(args.example or [])
    products = [enrol(name, image, box) for name, box in boxes.items()]
    if not products:
        products = [Product.load(path) for path in sorted(args.products.glob("*.npz"))]
    if not products:
        raise SystemExit(f"no products in {args.products}: run 'enrol' first, or pass --example NAME=X,Y,W,H")
    names = [p.name for p in products]
    result = find(image, products)
    stem = args.out / args.image.stem
    write_image(stem.with_name(f"{stem.name}_found.jpg"), render.labelled(image, result, names))
    write_image(stem.with_name(f"{stem.name}_steps.jpg"), render.explained(image, result, names, boxes))
    report = {
        "image": args.image.name,
        "counts": {name: sum(f.name == name for f in result.found) for name in names},
        "thresholds": {name: round(value, 3) for name, value in result.thresholds.items()},
        "windows": result.funnel,
        "milliseconds": {stage: round(ms, 1) for stage, ms in result.timings.items()},
        "objects": [f.as_dict() for f in result.found],
    }
    stem.with_name(f"{stem.name}_found.json").write_text(json.dumps(report, indent=1))
    for name, count in report["counts"].items():
        print(f"{name}: {count}")
    for f in result.found:
        print(f"  {f.name:<10} score {f.score:.2f}  box {f.box}")
    print(f"{sum(result.timings.values()):.0f} ms  ->  {stem.parent}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finder", description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, run, text in (
        ("enrol", cmd_enrol, "learn a product from one box"),
        ("find", cmd_find, "find every instance in a photo"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("image", type=Path)
        sub.add_argument(
            "--example",
            action="append",
            type=parse_example,
            metavar="NAME=X,Y,W,H",
            help="box around one example",
        )
        sub.add_argument(
            "--products", type=Path, default=Path("products"), help="folder of enrolled products"
        )
        if name == "enrol":
            sub.add_argument("--draw", action="append", metavar="NAME", help="drag the box on screen instead")
        else:
            sub.add_argument("--out", type=Path, default=Path("outputs"))
        sub.set_defaults(run=run)
    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
