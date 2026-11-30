"""
Backfocus (corrector spacing) and tilt from a focus sweep.

The method follows Hocus Focus's Aberration Inspector and KStars' version of
it: step the focuser through focus, measure star HFR in a 3x3 grid of
regions, fit each region's V-curve, and compare where each region comes to
focus. With the spacing wrong, a corrector leaves the field curved, so the
corners focus at a different focuser position than the center. The
difference, converted to microns in the image plane, is the backfocus
error. Left/right and top/bottom differences are tilt.

Two additions make it work for an SCT whose focuser moves the primary mirror,
where a focuser step is not a fixed number of image-plane microns:

- Microns per step come from the V-curve itself. Far from focus a star is a
  blur disk of radius dz/(2N) for an image-plane defocus dz at focal ratio N,
  so the HFR's asymptotic slope in pixels per step fixes microns per step.
- Runs at two or more spacings give backfocus error as a function of spacing,
  and its zero crossing is the spacing to use. That needs neither the step
  size nor which way the focuser counts.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from frame_quality_engine import Star, find_stars

TILE_NAMES = ["TL", "T", "TR", "L", "C", "R", "BL", "B", "BR"]
CENTER = 4
CORNERS = (0, 2, 6, 8)

# A tile needs this many stars in a frame for its HFR to count.
MIN_STARS_PER_TILE = 3
# And this many sweep points with a measurement to fit its curve.
MIN_POINTS_PER_FIT = 5
# Defocused donuts get big; let the detector keep them.
MAX_DONUT_AREA_PX = 40000
MAX_STARS_PER_FRAME = 400

DEFAULT_CENTRAL_OBSTRUCTION = 0.36  # C9.25: 85 mm secondary baffle / 235 mm aperture
GREEN_MICRONS = 0.55


def tile_of(x: float, y: float, width: int, height: int) -> int:
    """3x3 grid index, row-major from the first image row (TL, T, TR, L, C, ...)."""
    col = min(2, max(0, int(3 * x / width)))
    row = min(2, max(0, int(3 * y / height)))
    return row * 3 + col


def critical_focus_zone_microns(focal_ratio: float) -> float:
    """The +/- depth of focus Hocus Focus uses: 2.44 N^2 lambda."""
    return 2.44 * focal_ratio ** 2 * GREEN_MICRONS


def annulus_mean_radius_factor(obstruction: float) -> float:
    """Flux-weighted mean radius of a uniform annulus, as a fraction of its outer radius."""
    e = obstruction
    return (2.0 / 3.0) * (1.0 - e ** 3) / (1.0 - e ** 2)


@dataclass(frozen=True)
class FrameMeasurement:
    position: float  # Focuser position
    tile_hfr: List[Optional[float]]  # Median HFR per tile, pixels; None if too few stars
    tile_stars: List[int]
    pixel_microns: Optional[float] = None  # Binned pixel size, from the FITS header

    def describe(self) -> str:
        cells = [f"{name} {hfr:.2f}({n})" if hfr is not None else f"{name} -({n})"
                 for name, hfr, n in zip(TILE_NAMES, self.tile_hfr, self.tile_stars)]
        return f"pos {self.position:.0f}: " + ", ".join(cells)


@dataclass(frozen=True)
class CurveFit:
    """HFR = sqrt(a^2 + s^2 (x - best)^2), a hyperbola: fitted as a parabola in HFR^2."""
    best_position: float
    min_hfr: float
    slope_px_per_step: float  # Asymptotic dHFR/dposition
    r_squared: float
    points: int

    def hfr_at(self, position: float) -> float:
        return math.sqrt(self.min_hfr ** 2 + (self.slope_px_per_step * (position - self.best_position)) ** 2)


@dataclass(frozen=True)
class OpticsSettings:
    focal_ratio: float
    central_obstruction: float = DEFAULT_CENTRAL_OBSTRUCTION
    microns_per_step: Optional[float] = None  # None: derive from the V-curve slope
    focuser_increases_outward: bool = True  # Higher position = focus farther behind the corrector


@dataclass
class BackfocusResult:
    fits: Dict[int, CurveFit]
    delta_steps: float  # Corners' best focus minus the center's, in focuser steps
    microns_per_step: Optional[float]
    microns_per_step_source: str
    cfz_microns: float
    lr_tilt_microns: Optional[float] = None
    tb_tilt_microns: Optional[float] = None
    corner_deltas_microns: Dict[int, float] = field(default_factory=dict)

    @property
    def delta_microns(self) -> Optional[float]:
        return None if self.microns_per_step is None else self.delta_steps * self.microns_per_step

    @property
    def within_cfz(self) -> Optional[bool]:
        return None if self.delta_microns is None else abs(self.delta_microns) < self.cfz_microns

    def direction(self, focuser_increases_outward: bool) -> str:
        """Which way the sensor should move, following Hocus Focus and KStars."""
        sign = 1.0 if focuser_increases_outward else -1.0
        return "TOWARDS" if sign * self.delta_steps > 0 else "AWAY FROM"

    def summary(self, focuser_increases_outward: bool) -> str:
        lines = []
        center = self.fits[CENTER]
        lines.append(f"Center best focus {center.best_position:.0f}; corners average "
                     f"{center.best_position + self.delta_steps:.0f} ({self.delta_steps:+.1f} steps).")
        if self.delta_microns is not None:
            verdict = "within" if self.within_cfz else "OUTSIDE"
            lines.append(f"Backfocus error {abs(self.delta_microns):.0f} µm ({verdict} the ±{self.cfz_microns:.0f} µm "
                         f"critical focus zone). Move the sensor {self.direction(focuser_increases_outward)} "
                         f"the corrector.")
            lines.append(f"Focuser: {self.microns_per_step:.2f} µm/step ({self.microns_per_step_source}).")
        if self.lr_tilt_microns is not None and self.tb_tilt_microns is not None:
            lines.append(f"Tilt: left-right {self.lr_tilt_microns:+.0f} µm, top-bottom {self.tb_tilt_microns:+.0f} µm.")
        return "\n".join(lines)


@dataclass(frozen=True)
class SpacingFit:
    optimal_spacing_mm: float
    steps_per_mm: float  # How fast the backfocus error changes with spacing
    runs: int


class BackfocusEngine:
    def measure_frame(self, image: np.ndarray, position: float,
                      pixel_microns: Optional[float] = None) -> FrameMeasurement:
        stars, _ = find_stars(image, max_area_px=MAX_DONUT_AREA_PX, max_stars=MAX_STARS_PER_FRAME)
        height, width = np.asarray(image).shape
        by_tile: List[List[Star]] = [[] for _ in range(9)]
        for star in stars:
            by_tile[tile_of(star.x, star.y, width, height)].append(star)
        hfrs = [float(np.median([s.hfr for s in tile])) if len(tile) >= MIN_STARS_PER_TILE else None
                for tile in by_tile]
        return FrameMeasurement(position, hfrs, [len(tile) for tile in by_tile], pixel_microns)

    def fit_curve(self, positions: Sequence[float], hfrs: Sequence[float]) -> Optional[CurveFit]:
        x = np.asarray(positions, dtype=float)
        y = np.asarray(hfrs, dtype=float)
        if len(x) < MIN_POINTS_PER_FIT or np.ptp(x) <= 0:
            return None
        # Centre and scale x for a well-conditioned fit.
        x0, scale = float(np.mean(x)), float(np.ptp(x))
        u = (x - x0) / scale
        p2, p1, p0 = np.polyfit(u, y ** 2, 2)
        if p2 <= 0:
            return None
        best_u = -p1 / (2.0 * p2)
        min_sq = p0 - p1 ** 2 / (4.0 * p2)
        if min_sq <= 0 or not (u.min() <= best_u <= u.max()):
            return None
        model = np.sqrt(np.clip(np.polyval([p2, p1, p0], u), 0.0, None))
        total = float(np.sum((y - y.mean()) ** 2))
        r_squared = 1.0 - float(np.sum((y - model) ** 2)) / total if total > 0 else 0.0
        return CurveFit(best_position=x0 + best_u * scale, min_hfr=math.sqrt(min_sq),
                        slope_px_per_step=math.sqrt(p2) / scale, r_squared=r_squared, points=len(x))

    def analyze(self, frames: Sequence[FrameMeasurement], optics: OpticsSettings) -> Optional[BackfocusResult]:
        fits: Dict[int, CurveFit] = {}
        for tile in range(9):
            points = [(f.position, f.tile_hfr[tile]) for f in frames if f.tile_hfr[tile] is not None]
            if len(points) >= MIN_POINTS_PER_FIT:
                fit = self.fit_curve([p for p, _ in points], [h for _, h in points])
                if fit is not None:
                    fits[tile] = fit
        corners = [fits[t].best_position for t in CORNERS if t in fits]
        if CENTER not in fits or len(corners) < 2:
            return None
        center = fits[CENTER].best_position
        delta_steps = float(np.mean(corners)) - center

        microns_per_step, source = optics.microns_per_step, "entered"
        if not microns_per_step:
            microns_per_step, source = self.microns_per_step_from_slope(fits, frames, optics), "from V-curve slope"
        result = BackfocusResult(fits, delta_steps, microns_per_step, source,
                                 critical_focus_zone_microns(optics.focal_ratio))
        if microns_per_step:
            # Like KStars: each tile's offset from the center in microns, then sides averaged.
            deltas = {t: (fits[t].best_position - center) * microns_per_step for t in fits}
            result.corner_deltas_microns = {t: deltas[t] for t in CORNERS if t in deltas}
            left = [deltas[t] for t in (0, 3, 6) if t in deltas]
            right = [deltas[t] for t in (2, 5, 8) if t in deltas]
            top = [deltas[t] for t in (0, 1, 2) if t in deltas]
            bottom = [deltas[t] for t in (6, 7, 8) if t in deltas]
            if left and right:
                result.lr_tilt_microns = float(np.mean(left) - np.mean(right))
            if top and bottom:
                result.tb_tilt_microns = float(np.mean(top) - np.mean(bottom))
        return result

    def microns_per_step_from_slope(self, fits: Dict[int, CurveFit], frames: Sequence[FrameMeasurement],
                                    optics: OpticsSettings) -> Optional[float]:
        """
        A defocus of dz microns makes an annular blur disk of radius dz/(2N), whose
        HFR is k*dz/(2N) with k from the central obstruction. So the V-curve's
        asymptotic slope s (px/step) gives dz per step = s * pixel * 2N / k.
        """
        pixel = next((f.pixel_microns for f in frames if f.pixel_microns), None)
        if pixel is None or CENTER not in fits:
            return None
        slopes = [fit.slope_px_per_step for fit in fits.values() if fit.r_squared > 0.9]
        if not slopes:
            return None
        k = annulus_mean_radius_factor(optics.central_obstruction)
        return float(np.median(slopes)) * pixel * 2.0 * optics.focal_ratio / k

    def optimal_spacing(self, runs: Sequence[dict]) -> Optional[SpacingFit]:
        """
        Fits backfocus error (steps) against spacing (mm) across runs and solves
        for zero error. Sign and step size cancel, so it holds for any focuser.
        """
        usable = [(float(r["spacing_mm"]), float(r["delta_steps"])) for r in runs
                  if r.get("spacing_mm") is not None and r.get("delta_steps") is not None]
        spacings = np.array([s for s, _ in usable])
        if len(usable) < 2 or np.ptp(spacings) < 0.05:
            return None
        slope, intercept = np.polyfit(spacings, [d for _, d in usable], 1)
        if abs(slope) < 1e-9:
            return None
        return SpacingFit(-intercept / slope, float(slope), len(usable))
