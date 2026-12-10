<div align="center">

# Detectorless Object Finder

**Point at one example of a new product, and find the others in the photo.**<br>
Classical computer vision only: no detector, no training, no labelled data.

[![CI](https://github.com/Anish-2005/detectorless-object-finder/actions/workflows/ci.yml/badge.svg)](https://github.com/Anish-2005/detectorless-object-finder/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![Dependencies: NumPy and OpenCV](https://img.shields.io/badge/dependencies-NumPy%20%2B%20OpenCV-5c6ac4)
![Trained models: none](https://img.shields.io/badge/trained%20models-none-2ea44f)

[How it works](#how-it-works) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [Limits](#limits) &nbsp;·&nbsp; [Design notes](docs/approach.md)

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.webp">
  <img src="docs/images/hero-light.webp" width="100%" alt="Left: one example apple and one example orange. Right: five apples and four oranges found, outlined and labelled in the photo.">
</picture>

</div>

## The problem

A new product reaches the production line tomorrow. There are no labelled photos and no time to train a detector, but
the camera still has to find every one.

The least anyone can do is point at it once. So this asks for **one box around one example of each product**, and
nothing else.

<table align="center">
  <tr>
    <td align="center" width="25%"><h3>9 of 9</h3>fruits found in<br>the photo above</td>
    <td align="center" width="25%"><h3>0.7 s</h3>per photo, on<br>one CPU thread</td>
    <td align="center" width="25%"><h3>32 MB</h3>working<br>memory</td>
    <td align="center" width="25%"><h3>&lt; 20 KB</h3>per learned<br>product</td>
  </tr>
</table>

## How it works

<table>
  <tr>
    <td width="20%"><img src="docs/images/step-1.webp" alt="A box around one apple in a pile of five"></td>
    <td width="20%"><img src="docs/images/step-2.webp" alt="The pile as one bright blob on black"></td>
    <td width="20%"><img src="docs/images/step-3.webp" alt="Dozens of overlapping candidate outlines on the pile"></td>
    <td width="20%"><img src="docs/images/step-4.webp" alt="The edges of each apple glowing on black"></td>
    <td width="20%"><img src="docs/images/step-5.webp" alt="Each of the five apples cleanly outlined"></td>
  </tr>
  <tr>
    <th>1. Learn</th>
    <th>2. Map colour</th>
    <th>3. Search</th>
    <th>4. Check edges</th>
    <th>5. Separate</th>
  </tr>
  <tr valign="top">
    <td>One box teaches it the product's colour, outline and texture.</td>
    <td>Each pixel is scored on how much its colour looks like the product.</td>
    <td>The outline slides over every position and size.</td>
    <td>Colour sees one blob. Edges show where each fruit ends.</td>
    <td>Each find claims its pixels, so nothing is counted twice.</td>
  </tr>
</table>

After step 5 it looks once more, for fruit hidden behind what it has already found.

### What counts as a match

| Evidence | Weight | The question it answers |
|:--|:-:|:--|
| **Edges** | 50% | Does the outline sit on real edges, with none crossing inside it? |
| **Colour** | 30% | Is the inside the product's colour? |
| **Texture** | 15% | Is the surface as smooth or as rough? |
| **Contrast** | 5% | Does that colour stop at the outline? |

Nobody has to choose a pass mark. For each product, the method takes its best match, spoils it on purpose (shifted,
shrunk, enlarged), and sets the bar between the good placements and the bad ones.

### Why it is cheap

Cheap tests run first, so almost nothing reaches the expensive ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/funnel-dark.webp">
  <img src="docs/images/funnel-light.webp" width="100%" alt="Windows still in the running after each test: 46,281, then 6,669, then 2,872, then 120, and 9 accepted as fruit.">
</picture>

## Results

| The photo it learned from | A second photo, same two examples |
|:-:|:-:|
| ![Five apples and four oranges, labelled with scores](outputs/fruit_found.jpg) | ![Four apples and four oranges, labelled with scores](outputs/fruit_pile_found.jpg) |

| Test | Found | False finds | Run it |
|:--|:-:|:-:|:--|
| Two real photos, 30 runs with different examples | **250 of 255** | 0 | `python bench/photos.py` |
| 40 random synthetic scenes | **362 of 362** | 0 | `python bench/benchmark.py` |

> [!NOTE]
> These numbers are a best case. The method was developed on these two photos, and synthetic scenes are kinder than real
> ones, so expect less on new photos. The slivers of fruit at the back of each pile are not counted.

<details>
<summary><b>Where the five misses were</b></summary>
<br>

Three were the same mostly hidden apple. In the other two, two overlapping oranges were taken for one.

</details>

## Quick start

```bash
git clone https://github.com/Anish-2005/detectorless-object-finder.git
cd detectorless-object-finder
pip install -e .
```

**Find the fruit**, using the apple and orange it has already learned:

```bash
finder find images/fruit_pile.jpg
```

**Teach it your own product**: drag a box around one of each, then search any photo.

```bash
finder enrol photo.jpg --draw bottle --draw carton --products my_products
finder find photo.jpg --products my_products
```

Each search writes three files to `outputs/`: the labelled photo, a picture of every step, and a JSON report with each
object's label, score, box and outline.

<details>
<summary><b>Use it from Python</b></summary>
<br>

```python
import cv2
from finder import enrol, find

photo = cv2.imread("images/fruit.jpg")
apple = enrol("apple", photo, box=(201, 474, 164, 153))  # x, y, width, height

for item in find(photo, [apple]).found:
    print(item.name, round(item.score, 2), item.box)
```

</details>

## Limits

| It struggles when | Because |
|:--|:--|
| More than about 70% of an object is hidden | Too little is left to match |
| The product is the colour of the background | Colour is what narrows the search |
| Some objects are much nearer the camera than others | It searches 0.6 to 1.4 times the example's size |
| Items of one product look very different | One example has to stand for all of them |
| Something else looks the same | It matches appearance, not meaning |

It has not been timed on an actual edge board. The 0.7 s is plain Python on a laptop, so a C++ port has room to be
faster.

## Project structure

```text
finder/
  product.py     learn a product from one box
  colour.py      describe a region: colour
  texture.py     describe a region: texture
  search.py      search the image with the cascade
  pipeline.py    decide what counts as a match, and separate overlaps
  render.py      draw the results
tests/           20 tests, one of which enforces the no-detector rule
bench/           accuracy, speed and memory measurements
docs/            design notes, and the script that draws this page's pictures
```

## Credits

Photos by [MicroAssist on Flickr](https://www.flickr.com/photos/77882034@N07/), [CC BY-SA 2.0](images/CREDITS.md). The
marked-up versions carry the same licence.
