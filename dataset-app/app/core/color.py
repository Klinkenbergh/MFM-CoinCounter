"""Coarse color pre-classification of a coin crop.

Euro coins fall into three visually distinct groups:

* **copper** (1/2/5c)  — reddish-brown (redder than yellow)
* **gold** (10/20/50c) — yellow/brass (yellower than red)
* **bimetallic** (100/200c, i.e. 1/2 EUR) — a gold ring **and** a silver
  (nickel) ring/centre.

The most robust bimetallic cue is **radial saturation contrast**: a bimetallic
coin has a silver region whose saturation differs strongly from the gold
region, while copper/gold coins are radially uniform in saturation. This holds
even when the silver is warm/dark (oxidised), which is why it transfers across
lighting conditions and coin wear.

Classifier signals (over the interior disk of the crop):

* ``redness - yellowness = mean(R-G) - mean(G-B)`` separates copper (positive)
  from gold (negative). Comparing two channels of the *same* crop makes it
  robust to warm/dim lighting.
* ``|sat(centre) - sat(ring)|`` (saturation contrast) detects bimetallic.
* the fraction of low-saturation (bright silver) pixels is a secondary
  bimetallic cue for coins where the centre/ring sampling is off-centre.

Thresholds live in :class:`ColorConfig` and are tuned against the pre-labeled
datasets and the (visually checked) custom images.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.labels import Group


@dataclass
class ColorConfig:
    """Thresholds for the RGB-feature color classifier."""

    #: Fraction of the crop used as the interior disk (0..1).
    interior_scale: float = 0.95
    #: Fraction of the radius used as the "centre" disk.
    center_scale: float = 0.40
    #: Inner radius (fraction) of the "ring" band.
    ring_inner: float = 0.70
    #: Outer radius (fraction) of the "ring" band.
    ring_outer: float = 0.95
    #: ``redness - yellowness`` at/above this -> copper; below -> gold.
    copper_redness_margin: float = 5.0
    #: Saturation contrast (``|sat(centre) - sat(ring)|``) at/above this ->
    #: bimetallic.
    bimetallic_sat_contrast: float = 0.08
    #: ``S < lowsat_thresh`` counts a pixel as bright silver/nickel.
    lowsat_thresh: float = 0.25
    #: Fraction of low-saturation pixels at/above this -> bimetallic (fallback).
    bimetallic_lowsat_frac: float = 0.20


def _interior_mask(shape: tuple[int, int], scale: float) -> np.ndarray:
    h, w = shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    radius = scale * min(h, w) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2


def _saturation_contrast(sat: np.ndarray, config: ColorConfig) -> float:
    """Absolute difference between mean centre and mean ring saturation."""
    h, w = sat.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    radius = min(h, w) / 2.0
    center = d2 <= (config.center_scale * radius) ** 2
    ring = (d2 <= (config.ring_outer * radius) ** 2) & (d2 >= (config.ring_inner * radius) ** 2)
    if not center.any() or not ring.any():
        return 0.0
    return float(abs(float(sat[center].mean()) - float(sat[ring].mean())))


def classify_group(rgb_crop: np.ndarray, config: ColorConfig | None = None) -> Group:
    """Classify a coin crop (HxWx3 uint8 RGB) into a coarse group."""
    config = config or ColorConfig()
    if rgb_crop.size == 0 or rgb_crop.shape[0] < 2 or rgb_crop.shape[1] < 2:
        return "gold"

    rgb = rgb_crop.astype(np.float32)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    mask = _interior_mask(rgb_crop.shape, config.interior_scale)
    n = int(mask.sum())
    if n == 0:
        return "gold"

    redness = float((r[mask] - g[mask]).mean())
    yellowness = float((g[mask] - b[mask]).mean())

    hsv = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    sat_contrast = _saturation_contrast(sat, config)
    frac_lowsat = int(((sat < config.lowsat_thresh) & mask).sum()) / n

    # Bimetallic coins have a silver region whose saturation differs from the
    # gold region, or (fallback) a large low-saturation (bright silver) region.
    # Checked first because a bimetallic coin can also be reddish (its gold ring
    # may be copper-toned), which would otherwise trip the copper rule.
    if sat_contrast >= config.bimetallic_sat_contrast or frac_lowsat >= config.bimetallic_lowsat_frac:
        return "bimetallic"

    # Copper is redder than it is yellow; gold is yellower than it is red.
    if redness - yellowness >= config.copper_redness_margin:
        return "copper"
    return "gold"
