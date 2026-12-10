import json
import re
from pathlib import Path

import numpy as np
import pytest

from finder import Product, enrol, find
from finder.__main__ import main, read_image, write_image
from tests.scenes import box_of, draw

ROOT = Path(__file__).parents[1]
SIZE = (600, 800)
APPLES = [
    ("apple", 130, 160, 115),
    ("apple", 248, 172, 120),
    ("apple", 600, 130, 115),
    ("apple", 680, 430, 105),
]
ORANGES = [
    ("orange", 390, 220, 110),
    ("orange", 486, 260, 115),
    ("orange", 415, 330, 108),
    ("orange", 160, 450, 112),
]
MIXED = APPLES + ORANGES


@pytest.fixture(scope="module")
def products():
    scene = draw(MIXED, SIZE)
    return [enrol("apple", scene, box_of(APPLES[2])), enrol("orange", scene, box_of(ORANGES[3]))]


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return overlap / (aw * ah + bw * bh - overlap)


def assert_matches(result, objects, at_least=0.6):
    """Every object found once under its own name, and nothing else found."""
    assert sorted(f.name for f in result.found) == sorted(o[0] for o in objects)
    for obj in objects:
        assert max(iou(f.box, box_of(obj)) for f in result.found if f.name == obj[0]) >= at_least, obj


def test_finds_and_labels_every_instance(products):
    assert_matches(find(draw(MIXED, SIZE), products), MIXED)


@pytest.mark.parametrize(
    "background", [(70, 100, 140), (60, 60, 60), (150, 120, 90)], ids=["wood", "dark", "blue"]
)
def test_background_does_not_matter(products, background):
    assert_matches(find(draw(MIXED, SIZE, background=background, seed=3), products), MIXED)


def test_a_saved_product_finds_itself_in_a_new_photo(products, tmp_path):
    for product in products:
        product.save(tmp_path / f"{product.name}.npz")
        assert (tmp_path / f"{product.name}.npz").stat().st_size < 60_000  # fits any edge device
    loaded = [Product.load(path) for path in sorted(tmp_path.glob("*.npz"))]
    moved = [(name, 800 - x, 600 - y, w) for name, x, y, w in MIXED]
    assert_matches(find(draw(moved, SIZE, seed=9, light=0.25), loaded), moved)


def test_size_may_differ_from_the_example(products):
    objects = [
        ("apple", 150, 180, 85),
        ("apple", 400, 200, 145),
        ("orange", 200, 430, 88),
        ("orange", 560, 400, 140),
    ]
    assert_matches(find(draw(objects, SIZE), products), objects)


def test_half_hidden_neighbour_is_kept(products):
    objects = [("apple", 300, 300, 120), ("apple", 375, 320, 120), ("orange", 600, 150, 110)]
    result = find(draw(objects, SIZE), products)
    assert sorted(f.name for f in result.found) == ["apple", "apple", "orange"]


def test_nothing_is_found_where_there_is_nothing(products):
    assert find(draw([], SIZE), products).found == []


def test_an_absent_product_is_not_reported(products):
    assert_matches(find(draw(ORANGES, SIZE), products), ORANGES)


def test_an_unknown_object_is_ignored(products):
    assert_matches(find(draw([*MIXED, ("carton", 300, 500, 70)], SIZE), products), MIXED)


def test_long_products_are_found_at_any_angle():
    cartons = [
        ("carton", 150, 180, 80, 0),
        ("carton", 400, 200, 80, 45),
        ("carton", 620, 220, 80, 90),
        ("carton", 300, 460, 80, 20),
    ]
    scene = draw(cartons, SIZE)
    result = find(scene, [enrol("carton", scene, box_of(cartons[0]))])
    assert len(result.found) == 4
    for _, cx, cy, *_ in cartons:
        assert any(
            abs(f.box[0] + f.box[2] / 2 - cx) < 20 and abs(f.box[1] + f.box[3] / 2 - cy) < 20
            for f in result.found
        )


def test_same_input_gives_the_same_answer(products):
    scene = draw(MIXED, SIZE)
    first, second = find(scene, products), find(scene, products)
    assert [f.as_dict() for f in first.found] == [f.as_dict() for f in second.found]


def test_cascade_rejects_most_windows_early(products):
    for stages in find(draw(MIXED, SIZE), products).funnel.values():
        assert stages["stage1"] < 0.25 * stages["searched"]
        assert stages["stage3"] < 0.01 * stages["searched"]


@pytest.mark.parametrize("box", [(0, 0, 4, 4), (-5, 10, 50, 50), (780, 10, 50, 50)])
def test_a_bad_example_box_is_refused(box):
    with pytest.raises(ValueError):
        enrol("apple", np.zeros((*SIZE, 3), np.uint8), box)


@pytest.mark.parametrize(
    ("photo", "apples", "oranges"),
    [("fruit.jpg", 5, 4), ("fruit_pile.jpg", 4, 4)],
    ids=["own photo", "new photo"],
)
def test_real_photos(photo, apples, oranges):
    """Both photos, with products learned from one apple and one orange in the first."""
    learned = read_image(ROOT / "images" / "fruit.jpg")
    products = [enrol("apple", learned, (201, 474, 164, 153)), enrol("orange", learned, (634, 418, 199, 198))]
    names = [f.name for f in find(read_image(ROOT / "images" / photo), products).found]
    assert (names.count("apple"), names.count("orange")) == (apples, oranges)


def test_command_line_writes_picture_and_report(tmp_path, capsys):
    photo = tmp_path / "line.jpg"
    write_image(photo, draw(MIXED, SIZE))
    examples = [f"{o[0]}={','.join(map(str, box_of(o)))}" for o in (APPLES[2], ORANGES[3])]
    flags = [part for example in examples for part in ("--example", example)]

    main(["enrol", str(photo), "--products", str(tmp_path / "products"), *flags])
    main(["find", str(photo), "--products", str(tmp_path / "products"), "--out", str(tmp_path / "out")])

    report = json.loads((tmp_path / "out" / "line_found.json").read_text())
    assert report["counts"] == {"apple": 4, "orange": 4}
    assert (tmp_path / "out" / "line_found.jpg").is_file() and (tmp_path / "out" / "line_steps.jpg").is_file()
    assert "apple: 4" in capsys.readouterr().out


def test_the_rule_no_pretrained_models():
    """The brief bans detectors. Nothing here may load a network, or even import a library that could."""
    banned = re.compile(
        r"torch|tensorflow|onnx|keras|ultralytics|transformers|cv2\.dnn|CascadeClassifier|readNet"
    )
    for source in (ROOT / "finder").glob("*.py"):
        assert not banned.search(source.read_text(encoding="utf-8")), source.name
