"""
Star-shape checks that run before a frame is sent to TheSkyX for plate solving.

TSX's All Sky Image Link can run for minutes on a frame of trailed stars (the
mount shaking while a knob is turned), and TSX can't cancel a solve or accept
another command until it finishes. A frame that fails these checks is skipped
instead of being solved.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Tuned on 2026-11-28 frames (2 s, 4x4 binned, about 3.7"/px). TSX's own
# source catalog gave a median elongation of 1.26-1.40 for steady frames,
# 1.6 while a knob was being turned, and 1.85-2.15 for the frames that solved
# slowly or hung TSX. This engine's values track those to within about 0.1.
MAX_MEDIAN_ELONGATION = 1.7
MIN_STAR_COUNT = 10

DETECTION_SIGMA = 5.0
MIN_STAR_AREA_PX = 5
MAX_STAR_AREA_PX = 2500
BACKGROUND_TILE_PX = 64
EDGE_MARGIN_PX = 4
MAX_STARS_MEASURED = 60


@dataclass(frozen=True)
class Star:
    x: float
    y: float
    flux: float
    hfr: float  # Flux-weighted mean radius (NINA's HFR), pixels
    fwhm: float  # From second moments, pixels
    elongation: float  # Major/minor RMS


def _background(data: np.ndarray) -> np.ndarray:
    """A coarse median per tile, which stars barely move, scaled back up."""
    height, width = data.shape
    rows = max(1, height // BACKGROUND_TILE_PX)
    cols = max(1, width // BACKGROUND_TILE_PX)
    if rows * cols > 1:
        trimmed = data[:rows * BACKGROUND_TILE_PX, :cols * BACKGROUND_TILE_PX]
        tiles = trimmed.reshape(rows, BACKGROUND_TILE_PX, cols, BACKGROUND_TILE_PX)
        medians = np.median(tiles, axis=(1, 3)).astype(np.float32)
    else:
        medians = np.full((1, 1), np.median(data), dtype=np.float32)
    return cv2.resize(medians, (width, height), interpolation=cv2.INTER_LINEAR)


def _noise(residual: np.ndarray) -> float:
    sample = residual[::4, ::4]
    median = np.median(sample)
    return float(1.4826 * np.median(np.abs(sample - median)))


def _shape(cutout: np.ndarray, member: np.ndarray) -> Optional[tuple]:
    """Centroid, HFR, FWHM and elongation from intensity-weighted moments."""
    weights = np.where(member, np.clip(cutout, 0.0, None), 0.0)
    total = float(np.sum(weights))
    if total <= 0:
        return None
    ys, xs = np.mgrid[0:cutout.shape[0], 0:cutout.shape[1]]
    cx = float(np.sum(weights * xs)) / total
    cy = float(np.sum(weights * ys)) / total
    dx, dy = xs - cx, ys - cy
    covariance = np.array([[np.sum(weights * dx * dx), np.sum(weights * dx * dy)],
                           [np.sum(weights * dx * dy), np.sum(weights * dy * dy)]]) / total
    minor, major = np.linalg.eigvalsh(covariance)
    if minor <= 0:
        return None
    hfr = float(np.sum(weights * np.hypot(dx, dy))) / total
    fwhm = 2.3548 * float(np.sqrt((major + minor) / 2.0))
    return cx, cy, total, hfr, fwhm, float(np.sqrt(major / minor))


def find_stars(image: np.ndarray, max_area_px: int = MAX_STAR_AREA_PX,
               max_stars: Optional[int] = MAX_STARS_MEASURED) -> Tuple[List[Star], int]:
    """
    Detects stars (or defocused donuts) above DETECTION_SIGMA, skipping edges and
    saturated ones, and measures the brightest max_stars of them. Returns the
    measured stars and how many candidates passed the filters.
    """
    data = np.asarray(image, dtype=np.float32)
    residual = data - _background(data)
    noise = _noise(residual)
    if noise <= 0:
        return [], 0

    smoothed = cv2.GaussianBlur(residual, (0, 0), 1.0)
    mask = (smoothed > DETECTION_SIGMA * noise).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    height, width = data.shape
    saturation = float(np.max(data)) * 0.95
    candidates = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if not MIN_STAR_AREA_PX <= area <= max_area_px:
            continue
        if (x < EDGE_MARGIN_PX or y < EDGE_MARGIN_PX
                or x + w > width - EDGE_MARGIN_PX or y + h > height - EDGE_MARGIN_PX):
            continue
        if float(np.max(data[y:y + h, x:x + w])) >= saturation:
            continue
        flux = float(np.sum(residual[y:y + h, x:x + w][labels[y:y + h, x:x + w] == label]))
        candidates.append((flux, label, x, y, w, h))

    candidates.sort(reverse=True)
    stars = []
    for _, label, x, y, w, h in candidates[:max_stars]:
        shape = _shape(residual[y:y + h, x:x + w], labels[y:y + h, x:x + w] == label)
        if shape is not None:
            cx, cy, flux, hfr, fwhm, elongation = shape
            stars.append(Star(x + cx, y + cy, flux, hfr, fwhm, elongation))
    return stars, len(candidates)


@dataclass(frozen=True)
class FrameQuality:
    star_count: int
    median_fwhm_px: float
    median_elongation: float

    @property
    def is_shaky(self) -> bool:
        return self.star_count < MIN_STAR_COUNT or self.median_elongation > MAX_MEDIAN_ELONGATION

    def describe(self) -> str:
        return (f"{self.star_count} stars, median FWHM {self.median_fwhm_px:.1f} px, "
                f"median elongation {self.median_elongation:.2f}")


class FrameQualityEngine:
    def measure(self, image: np.ndarray) -> FrameQuality:
        stars, candidates = find_stars(image)
        if not stars:
            return FrameQuality(0, 0.0, 0.0)
        return FrameQuality(candidates, float(np.median([s.fwhm for s in stars])),
                            float(np.median([s.elongation for s in stars])))
