# detectorless-object-finder

Finds and labels every instance of a new product in a photo, starting from **one example box**. Classical computer
vision only: no detector, no training, no labelled data. It needs NumPy and OpenCV and nothing else.

[![ci](https://github.com/Anish-2005/detectorless-object-finder/actions/workflows/ci.yml/badge.svg)](https://github.com/Anish-2005/detectorless-object-finder/actions/workflows/ci.yml)

![Five apples and four oranges, each outlined and labelled](outputs/fruit_found.jpg)

It was shown one apple and one orange. It found all five apples and all four oranges, including the ones mostly hidden
behind others. It skips the slivers of one more apple and one more orange at the back. The same two examples then found
the fruit in [a second photo](outputs/fruit_pile_found.jpg), again skipping slivers.

## Try it

```bash
pip install -e .

# Find the fruit, using the example apple and orange already learned
finder find images/fruit_pile.jpg

# Or teach it your own: drag a box around one of each product, then search any photo
finder enrol photo.jpg --draw bottle --draw carton --products my_products
finder find photo.jpg --products my_products
```

`outputs/` then holds the labelled photo, a picture of what each step saw, and a JSON report.

## How it works

1. **Learn** the product from its one box: colour histogram, outline and surface texture.
2. **Map** how product-like each pixel's colour is, compared with the other products and this scene's background.
3. **Search** every position and size with a cascade: a cheap test on tens of thousands of windows, dear tests on a few
   dozen.
4. **Decide** with a threshold the method sets itself, by scoring deliberately bad placements of a good match.
5. **Explain away** overlaps: each accepted object claims its pixels, so duplicates vanish. Then look again for what is
   hidden behind.

![The six steps on the photo above](outputs/fruit_steps.jpg)

The reasoning behind each choice, and the limits, are in [docs/approach.md](docs/approach.md).

## Is it any good?

**On the two real photos**, it hardly matters which fruit you point at. Over 30 runs with different example fruits,
learned on one photo and searched on both, it found **250 of 255 fruits and nothing extra**, not counting slivers. Three
of the misses were a mostly hidden apple; in the other two, it took two oranges for one. These are also the photos it was
developed on, so expect less on new ones. (`python bench/photos.py`)

**On 40 random synthetic scenes** it had never seen, with touching fruit, mixed backgrounds, uneven light and sensor
noise, it found **362 of 362, with no false alarms**. Synthetic scenes are kinder than real ones, so read that as a
regression test and not as field accuracy. (`python bench/benchmark.py`)

## Is it light enough for an edge device?

| | |
|---|---|
| Time per photo | 0.7 s on one laptop CPU thread, no GPU |
| Working memory | 32 MB |
| A learned product | under 20 KB |
| Dependencies | NumPy and OpenCV |

That is plain Python. The inner loop is table lookups, so a C++ port or a lower working resolution has room to go faster.
It has not been timed on an actual edge board.

## Layout

| | |
|---|---|
| [finder/product.py](finder/product.py) | Learn a product from one box |
| [finder/colour.py](finder/colour.py), [finder/texture.py](finder/texture.py) | Describe a region |
| [finder/search.py](finder/search.py) | Search the image |
| [finder/pipeline.py](finder/pipeline.py) | Decide what counts as a match |
| [tests/](tests) | 20 tests, including one that enforces the no-detector rule |
| [docs/approach.md](docs/approach.md) | Why it works this way, and where it fails |

Photos: [MicroAssist on Flickr, CC BY-SA 2.0](images/CREDITS.md).
