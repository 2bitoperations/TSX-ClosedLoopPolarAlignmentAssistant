import math

import cv2
import numpy as np
import pytest

from backfocus_engine import (BackfocusEngine, CENTER, CORNERS, OpticsSettings, annulus_mean_radius_factor,
                              critical_focus_zone_microns, tile_of)

WIDTH, HEIGHT = 960, 640
PIXEL_UM = 3.76
FOCAL_RATIO = 6.3
OBSTRUCTION = 0.36
MICRONS_PER_STEP = 2.0
SEEING_SIGMA_PX = 1.0


def render(position, best_focus, seed=7, stars=220):
    """
    A star field at a focuser position. best_focus(x, y) gives where that part of
    the field focuses. Each star is an annular blur disk (the SCT's secondary)
    of radius |defocus|/(2N), softened by seeing.
    """
    rng = np.random.default_rng(seed)
    image = rng.normal(1000.0, 8.0, (HEIGHT, WIDTH)).astype(np.float32)
    positions = np.random.default_rng(99).uniform([30, 30], [WIDTH - 30, HEIGHT - 30], (stars, 2))
    fluxes = np.random.default_rng(98).uniform(4e4, 2e5, stars)
    patch = 61
    angles = np.random.default_rng(5).uniform(0, 2 * math.pi, 1500)
    radii_unit = np.sqrt(np.random.default_rng(6).uniform(OBSTRUCTION ** 2, 1.0, 1500))
    for (x, y), flux in zip(positions, fluxes):
        defocus_um = (position - best_focus(x, y)) * MICRONS_PER_STEP
        radius = abs(defocus_um) / (2 * FOCAL_RATIO) / PIXEL_UM
        canvas = np.zeros((patch, patch), np.float32)
        px = patch // 2 + (x % 1) + radius * radii_unit * np.cos(angles)
        py = patch // 2 + (y % 1) + radius * radii_unit * np.sin(angles)
        np.add.at(canvas, (np.clip(py.round().astype(int), 0, patch - 1),
                           np.clip(px.round().astype(int), 0, patch - 1)), flux / len(angles))
        canvas = cv2.GaussianBlur(canvas, (0, 0), SEEING_SIGMA_PX)
        x0, y0 = int(x) - patch // 2, int(y) - patch // 2
        ys, xs = slice(max(0, y0), min(HEIGHT, y0 + patch)), slice(max(0, x0), min(WIDTH, x0 + patch))
        image[ys, xs] += canvas[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return image


def field(curvature_steps=0.0, lr_tilt_steps=0.0, center=1000.0):
    """Best focus across the field: a bowl (spacing error) plus a left-right tilt."""
    def best(x, y):
        r2 = ((x - WIDTH / 2) ** 2 + (y - HEIGHT / 2) ** 2) / ((WIDTH / 2) ** 2 + (HEIGHT / 2) ** 2)
        return center + curvature_steps * r2 + lr_tilt_steps * (x - WIDTH / 2) / (WIDTH / 2)
    return best


def sweep(best_focus, center=1000.0, step=30.0, points=11):
    engine = BackfocusEngine()
    positions = [center + (i - (points - 1) / 2) * step for i in range(points)]
    return [engine.measure_frame(render(p, best_focus), p, PIXEL_UM) for p in positions]


OPTICS = OpticsSettings(focal_ratio=FOCAL_RATIO, central_obstruction=OBSTRUCTION)


def expected_corner_delta(curvature_steps, stars=220):
    """The corners' median star focus minus the centre's, from the rendered star positions."""
    best = field(curvature_steps=curvature_steps)
    positions = np.random.default_rng(99).uniform([30, 30], [WIDTH - 30, HEIGHT - 30], (stars, 2))
    focus = {t: [best(x, y) for x, y in positions if tile_of(x, y, WIDTH, HEIGHT) == t] for t in range(9)}
    return float(np.mean([np.median(focus[t]) for t in CORNERS]) - np.median(focus[CENTER]))


def test_flat_field_reports_no_backfocus_error():
    result = BackfocusEngine().analyze(sweep(field()), OPTICS)
    assert result.delta_steps == pytest.approx(0.0, abs=2.0)
    assert result.within_cfz


@pytest.mark.parametrize("curvature", [120.0, -120.0])
def test_curved_field_is_measured_with_its_sign(curvature):
    result = BackfocusEngine().analyze(sweep(field(curvature_steps=curvature)), OPTICS)
    assert result.delta_steps == pytest.approx(expected_corner_delta(curvature), abs=2.0)
    expected_direction = "TOWARDS" if curvature > 0 else "AWAY FROM"
    assert result.direction(focuser_increases_outward=True) == expected_direction
    assert result.direction(focuser_increases_outward=False) != expected_direction
    assert not result.within_cfz  # ~46 steps * 2 µm/step = 92 µm, beyond ±53 µm at f/6.3


def test_microns_per_step_comes_from_the_v_curve():
    result = BackfocusEngine().analyze(sweep(field(curvature_steps=60.0)), OPTICS)
    assert result.microns_per_step_source == "from V-curve slope"
    assert result.microns_per_step == pytest.approx(MICRONS_PER_STEP, rel=0.15)


def test_entered_microns_per_step_wins():
    optics = OpticsSettings(focal_ratio=FOCAL_RATIO, microns_per_step=2.5)
    result = BackfocusEngine().analyze(sweep(field()), optics)
    assert result.microns_per_step == 2.5
    assert result.microns_per_step_source == "entered"


def test_tilt_is_separated_from_backfocus():
    result = BackfocusEngine().analyze(sweep(field(curvature_steps=0.0, lr_tilt_steps=20.0)), OPTICS)
    assert result.delta_steps == pytest.approx(0.0, abs=3.0)
    # Left column focuses 2/3 * 20 steps lower than centre, right column as much higher.
    assert result.lr_tilt_microns == pytest.approx(-2 * (2 / 3) * 20.0 * MICRONS_PER_STEP, rel=0.25)
    assert abs(result.tb_tilt_microns) < 10.0


def test_curve_fit_recovers_a_hyperbola():
    positions = np.linspace(800, 1200, 11)
    hfr = np.sqrt(1.5 ** 2 + (0.02 * (positions - 1013.0)) ** 2)
    fit = BackfocusEngine().fit_curve(positions, hfr)
    assert fit.best_position == pytest.approx(1013.0, abs=0.01)
    assert fit.min_hfr == pytest.approx(1.5, abs=1e-6)
    assert fit.slope_px_per_step == pytest.approx(0.02, rel=1e-6)
    assert fit.r_squared > 0.999


def test_curve_whose_minimum_is_outside_the_sweep_is_rejected():
    positions = np.linspace(800, 1000, 9)
    hfr = np.sqrt(1.5 ** 2 + (0.02 * (positions - 1200.0)) ** 2)
    assert BackfocusEngine().fit_curve(positions, hfr) is None


def test_optimal_spacing_from_two_runs_is_independent_of_focuser_units():
    # Error grows 40 steps per mm and vanishes at 55.3 mm, whatever the sign convention.
    for steps_per_mm in (40.0, -40.0):
        runs = [{"spacing_mm": s, "delta_steps": steps_per_mm * (s - 55.3)} for s in (54.0, 56.5)]
        fit = BackfocusEngine().optimal_spacing(runs)
        assert fit.optimal_spacing_mm == pytest.approx(55.3)


def test_optimal_spacing_needs_two_distinct_spacings():
    engine = BackfocusEngine()
    assert engine.optimal_spacing([{"spacing_mm": 55.0, "delta_steps": 10.0}]) is None
    assert engine.optimal_spacing([{"spacing_mm": 55.0, "delta_steps": 10.0},
                                   {"spacing_mm": 55.0, "delta_steps": 12.0}]) is None


def test_reference_numbers():
    assert critical_focus_zone_microns(6.3) == pytest.approx(53.3, abs=0.1)
    assert annulus_mean_radius_factor(0.0) == pytest.approx(2 / 3)
    assert tile_of(0, 0, 900, 600) == 0 and tile_of(450, 300, 900, 600) == CENTER and tile_of(899, 599, 900, 600) == 8


def test_a_stray_point_at_the_end_of_the_sweep_is_dropped():
    # Like the 2026-11-29 sweep: the last frame lost its donuts and kept one small detection.
    positions = np.linspace(800, 1200, 11)
    hfr = np.sqrt(0.8 ** 2 + (0.02 * (positions - 1010.0)) ** 2)
    hfr[-1] = 1.3
    fit = BackfocusEngine().fit_curve(positions, hfr)
    assert fit.dropped == (1200.0,)
    assert fit.best_position == pytest.approx(1010.0, abs=1.0)


def test_vertex_is_kept_when_the_v_is_sharper_than_a_hyperbola():
    # Undersampled stars: a straight-sided V, whose HFR^2 parabola dips below zero.
    positions = np.linspace(800, 1200, 11)
    hfr = 0.3 + 0.02 * np.abs(positions - 1020.0)
    fit = BackfocusEngine().fit_curve(positions, hfr)
    assert fit is not None
    assert fit.best_position == pytest.approx(1020.0, abs=5.0)


def test_rejected_tiles_say_why():
    positions = np.linspace(800, 1000, 9)
    fit, reason = BackfocusEngine().fit_curve_explained(positions, np.sqrt(1.5 ** 2 + (0.02 * (positions - 1200.0)) ** 2))
    assert fit is None and "outside the sweep" in reason
    fit, reason = BackfocusEngine().fit_curve_explained(positions[:3], [3.0, 1.0, 3.0])
    assert fit is None and "points" in reason


def test_frames_too_far_from_focus_are_left_out():
    # A sweep started off focus: the low end runs into donuts the detector breaks up, so their
    # HFR comes back small and noisy, like the 2026-11-30 21:32 sweep.
    from backfocus_engine import FOCUS_WINDOW_FACTOR, FrameMeasurement
    positions = np.arange(800, 1325, 35.0)
    frames = []
    for p in positions:
        hfr = float(np.sqrt(1.8 ** 2 + (0.035 * (p - 1170.0)) ** 2))
        if p < 950:
            hfr = [2.6, 9.0, 3.1, 12.0, 4.2][int((p - 800) // 35) % 5]  # broken-up donuts
        frames.append(FrameMeasurement(p, [hfr] * 9, [30] * 9, 7.52))
    window = BackfocusEngine.focus_window(frames)
    assert window[0].position > 950
    assert all(max(f.tile_hfr) <= FOCUS_WINDOW_FACTOR * 1.8 + 0.5 for f in window)
    result = BackfocusEngine().analyze(frames, OPTICS)
    assert result.fits[CENTER].best_position == pytest.approx(1170.0, abs=3.0)
    assert result.frames_used == len(window) and result.frames_total == len(frames)


def test_spacing_fit_uses_microns_when_step_size_changes_between_runs():
    # The 2026-11-30 runs: a 14-step sweep moved focus about half as far per step as the
    # 20-step ones, so the steps disagree but the microns (steps x that run's µm/step) line up.
    runs = [{"spacing_mm": 10.0, "delta_steps": 36.6, "delta_microns": 199.0},
            {"spacing_mm": 20.0, "delta_steps": 21.4, "delta_microns": 53.0}]
    fit = BackfocusEngine().optimal_spacing(runs)
    assert fit.units == "µm"
    assert fit.optimal_spacing_mm == pytest.approx(23.6, abs=0.1)
    runs[0]["delta_microns"] = None  # One run without microns: fall back to steps
    assert BackfocusEngine().optimal_spacing(runs).units == "steps"
