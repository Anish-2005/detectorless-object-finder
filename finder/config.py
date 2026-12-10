"""Every tunable number in one place. None of them is specific to a product."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Search
    work_size: int = 640  # longest image side used for the search, in pixels
    scales: tuple[float, ...] = (
        0.62,
        0.70,
        0.78,
        0.86,
        0.93,
        1.0,
        1.08,
        1.17,
        1.28,
        1.4,
    )  # x the example's size
    stride: float = 0.10  # window step, as a fraction of the window's shorter side
    round_below: float = 1.15  # silhouettes rounder than this are not searched over rotation
    angles: tuple[float, ...] = (0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5)

    # Cascade: each stage is dearer than the one before and sees far fewer windows
    stage1_fill: float = 0.45  # mean product-likelihood of the box (4 reads per window)
    stage2_colour: float = 0.60  # mean product-likelihood inside the silhouette
    stage2_contrast: float = 0.18  # inside minus the ring just outside
    stage3_keep: int = 60  # best windows per product that get the boundary and texture tests

    # Match score weights: colour, contrast, boundary, texture
    weights: tuple[float, float, float, float] = (0.30, 0.05, 0.50, 0.15)
    min_visible: float = 0.55  # share of an object that earlier finds must not already explain
    min_visible_behind: float = 0.30  # the same, on the second look behind objects already found
    threshold_bounds: tuple[float, float] = (0.50, 0.75)  # sanity limits on the self-calibrated threshold

    refine_rounds: int = 3  # local position/size polish of each surviving window
    relearn: bool = True  # re-estimate colour from the first pass's confident finds, then search again


DEFAULT = Config()
