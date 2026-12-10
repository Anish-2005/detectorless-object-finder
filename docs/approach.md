# How it works

A new product arrives tomorrow. There is no labelled data and no time to train. The least anyone can do is point at
it once, so that is all this method asks for: **one box around one example of each product.**

```mermaid
flowchart LR
    box["One example box"] --> enrol["Learn: colour, outline, texture"]
    photo["Photo"] --> map["Colour-likelihood map"]
    enrol --> map
    map --> cascade["Search: window cascade"]
    cascade --> match["Decide: score and threshold"]
    match --> explain["Explain away overlaps"]
    explain --> behind["Look again behind what was found"]
    behind --> out["Labelled objects"]
    explain -. "relearn colour once" .-> map
```

## 1. Describe a region

| Cue | What it measures | Why it is there |
|---|---|---|
| Colour | Lab histogram, turned into P(product) against the other products *and this scene's background* | Strongest cue, and one table read per pixel. Lab separates brightness from hue, so shading matters less. |
| Contrast | Product colour inside the outline minus just outside it | Pins down size: a window that is too small sees product on both sides. |
| Boundary | Share of the outline lying on an image edge that runs the same way, minus creases inside it | Separates touching fruit of the same colour, where colour alone sees one blob. It counts for half the score. |
| Texture | Rotation-invariant local binary patterns | Tells apart surfaces of similar colour, such as smooth apple and pitted orange peel. |

The example is cut out of its box with GrabCut first, so the background in the corners is not learned as product.

## 2. Search the image

Slide the product's silhouette over every position and over ten sizes (and eight angles if it is not round). That is
tens of thousands of windows per product, so they go through a cascade that gets dearer as it gets emptier:

1. **Box sum.** Is the middle of the window product-coloured? Four reads of an integral image.
2. **Colour and contrast.** Is it product-coloured inside the silhouette and not outside?
3. **Boundary and texture.** Only for the best few dozen, which are also nudged to their exact position.

## 3. Decide what counts as a match

**The score** is a weighted sum of the four cues.

**The threshold is not hand-tuned.** The best match in the scene is deliberately spoiled: shifted half off, shrunk,
blown up. Those are the mistakes a detector makes, so the threshold goes halfway between them and good placements of
the same window. A new product brings its own threshold with it.

**Overlaps are explained away.** Ordinary non-maximum suppression compares boxes, so it deletes a real fruit that
overlaps a stronger one. Here, each accepted object claims its pixels and the rest are scored again on what is still
unclaimed. A duplicate has nothing left to stand on; a half-hidden neighbour does.

**Then it looks again.** A second search scores only the pixels nobody has claimed, and expects no edge where a nearer
object covers the outline. This is what finds the fruit at the back of a pile.

**Outlines** are traced last, by dynamic programming: the template's outline bends onto the strongest nearby edge.

## 4. Adapt

After a rough first pass, the surest finds widen the colour model and the search runs again. This is how one red
example can also cover a blushed or shaded one.

## What it cannot do

- **It matches appearance, not meaning.** A red ball the size of an apple would be called an apple.
- **Colour has to separate the product from the background.** An orange on an orange tray will fail.
- **It expects roughly one viewing distance.** Objects from 0.6 to 1.4 times the example's size are searched. On a photo
  with fruit receding into the distance, where the nearest was 2.5 times the size of the farthest, it miscounted and drew several outlines wrong.
- **One example has to look like the rest.** In that same photo the apples ranged from deep red to green, and one could
  not stand for all.
- **More than about 70% hidden is treated as not there.** Slivers at the back of the pile are skipped on purpose.
- **Products with several faces** (a carton's front and side) need one example box per face.

## What was tried and dropped

- **Colour-led scoring.** It was perfect on synthetic scenes and found 6 of 9 on the first real photo, because a pile of
  one kind of fruit is a single flat blob of colour. Boundary evidence now leads.
- **Watershed outlines.** They leaked across fruit of the same colour.
- **Forcing hidden fruit to match the size of visible fruit.** Sensible on paper, but it cut finds from 250 to 229 of 255.
