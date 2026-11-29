import math

import numpy as np
import pytest

from frame_quality_engine import FrameQualityEngine, MAX_MEDIAN_ELONGATION


def star_field(trail_px=0.0, angle_deg=-50.0, count=60, seed=3):
    """A noisy 1562x1044 frame like the 4x4-binned ASI frames, with Gaussian stars
    smeared along a line of trail_px pixels to mimic a shaking mount."""
    rng = np.random.default_rng(seed)
    height, width = 1044, 1562
    image = rng.normal(1000.0, 20.0, (height, width))
    ys, xs = np.mgrid[0:height, 0:width]
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    for _ in range(count):
        x0, y0 = rng.uniform(40, width - 40), rng.uniform(40, height - 40)
        flux = rng.uniform(3000.0, 20000.0)
        steps = max(1, int(trail_px * 2) + 1)
        window = (slice(int(y0) - 25, int(y0) + 25), slice(int(x0) - 25, int(x0) + 25))
        for t in np.linspace(-trail_px / 2, trail_px / 2, steps):
            cx, cy = x0 + t * dx, y0 + t * dy
            image[window] += (flux / steps) / (2 * math.pi * 1.2 ** 2) * np.exp(
                -((xs[window] - cx) ** 2 + (ys[window] - cy) ** 2) / (2 * 1.2 ** 2))
    return image


def test_steady_stars_pass():
    quality = FrameQualityEngine().measure(star_field())
    assert quality.star_count >= 50
    assert quality.median_elongation < 1.3
    assert not quality.is_shaky


def test_trailed_stars_are_flagged():
    quality = FrameQualityEngine().measure(star_field(trail_px=6.0))
    assert quality.median_elongation > MAX_MEDIAN_ELONGATION
    assert quality.is_shaky


def test_empty_frame_is_flagged():
    quality = FrameQualityEngine().measure(np.random.default_rng(1).normal(1000.0, 20.0, (1044, 1562)))
    assert quality.star_count < 10
    assert quality.is_shaky


def test_flat_frame_does_not_crash():
    quality = FrameQualityEngine().measure(np.zeros((100, 100)))
    assert quality.star_count == 0
    assert quality.is_shaky
