# Backfocus analysis: design notes

Background for the Backfocus tab (`backfocus_engine.py`, `backfocus_controller.py`,
`backfocus_window.py`). The README covers how to use it; this file covers why it works the
way it does, what was verified, and what hasn't been yet.

## The problem

The Starizona SCT Corrector IV on the C9.25 flattens the field only at its design
corrector-to-sensor spacing. Set the spacing wrong and the field comes out curved: the corners
focus at a different focuser position than the center. Caliper measurements haven't fixed it,
because the caliper can't see the optical path (filter thickness, window glass, where each
adapter's reference face really is). This tool measures the result optically instead.

## Method (follows Hocus Focus's Aberration Inspector and KStars)

1. Sweep the focuser through focus, one frame per position, using the TSX camera settings.
2. Detect stars with the shared `find_stars()` (the same detector the polar-alignment shake gate
   uses, with a larger area limit so defocused donuts survive). Bin stars into a 3×3 grid of
   tiles and take each tile's median HFR.
3. Per tile, fit `HFR² = a² + s²(x − best)²` as a quadratic in a centred, scaled position.
   That is a hyperbola in HFR. A fit is rejected if it opens downward, if its minimum is
   outside the sweep, or if it has fewer than 5 points.
4. delta = mean(corner best focus) − center best focus. That needs the center plus at least 2 corners.
5. Tilt, as in KStars: each tile's offset from the center in µm, then
   left-column mean − right-column mean, and top-row mean − bottom-row mean.
6. Pass/fail is checked against the critical focus zone, ±2.44·N²·λ with λ = 0.55 µm. At f/6.3
   that is ±53 µm.

Direction wording: if a higher focuser position means focus moves outward, a positive delta
(corners focus further out) means the sensor should move TOWARDS the corrector. This is the
same convention as Hocus Focus and KStars.

## Additions for a moving-mirror SCT

**Microns per step from the V-curve.** The C9.25 focuses by moving the primary mirror. Each
step shifts the image plane by roughly the mirror shift times the secondary's magnification
squared, and that isn't a published number. Far from focus a star is a uniform annulus of
outer radius dz/(2N) for an image-plane defocus dz. A uniform annulus with obstruction ratio ε
has a flux-weighted mean radius k = (2/3)(1−ε³)/(1−ε²) times its outer radius, and HFR as
measured here is that mean radius. So the asymptotic slope s (px/step) gives:

    µm/step = s · pixel_µm · 2N / k

The median slope is taken over tiles whose fit has R² > 0.9. Seeing and diffraction affect
only the near-focus part of the curve (the a² term), not the asymptote.

**Spacing from two or more runs.** Within the range you'd adjust, delta in steps is close to
linear in spacing. A least-squares line through (spacing_mm, delta_steps) across runs gives
the zero crossing. The step size and the focuser's sign cancel out, so this is the most
robust number the tool produces, and the one to trust over a single run's TOWARDS/AWAY.
Runs are stored in the config under `backfocus_runs`.

## Verification so far (synthetic only)

`test_backfocus_engine.py` renders 960×640 star fields at 3.76 µm/px and f/6.3, with
obstruction 0.36, 2.0 µm/step and 1 px seeing. Each star is an annular blur disk plus a
Gaussian, with a chosen best-focus field: a bowl for spacing error plus a linear left-right tilt.

| Check | Expected | Got |
|---|---|---|
| µm/step from slope | 2.0 | 2.03 |
| corner delta, ±120-step bowl | ≈46 (from the star medians) | within 0.05 steps, correct sign |
| flat field | 0 | within ±2 steps, inside CFZ |
| 20-step L-R tilt | −53 µm | within 25%; T-B < 10 µm |
| spacing zero crossing | 55.3 mm | 55.3 mm, either sign convention |

`test_backfocus_controller.py` drives a simulated focuser and camera. It checks the sweep
order, the outward-approach backlash handling, that Stop returns to the start position, and
that **Analyze Folder…** reproduces the live result.

The expected corner delta is computed from where the rendered stars actually sit (the median
per tile), not from the tile's geometric centre. The geometric value (26.7) differed from the
measured one (23.1) because a tile's stars aren't centred in it.

## Assumptions and open items

- **Focuser direction is not yet verified on hardware.** `move_focuser_to` assumes TSX's
  `focMoveOut` increases `focPosition`. Every move is read back and must land within 2 steps,
  so a wrong assumption stops the sweep instead of producing bad data.
- **Tilt labels follow the stored image orientation** (row 0 = top). If TSX displays frames
  flipped, left/right or top/bottom are mirrored. The magnitudes are unaffected.
- **Mirror flop / shift.** A moving primary can shift the image sideways, and that can change
  direction between moves. Stars move between tiles slightly but the tile medians tolerate it.
  If a sweep looks noisy, check the log's per-tile star counts.
- **The SCT's own field curvature changes with focus position.** Racking the primary changes
  the effective back focus and so the native curvature. Do all runs near the same focus
  position, i.e. move the camera, not the focus, between runs, then refocus by a small amount.
- **Linearity of delta vs spacing** holds near the optimum. Runs spanning 1–2 mm are fine;
  if three or more runs don't fall on a line, trust the pair nearest zero.
- **HFR saturation and seeing.** Saturated stars are dropped. With bad seeing the near-focus
  floor rises, but the best-focus position (the hyperbola's vertex) is unaffected to first order.
- **Not measured:** spherical aberration or coma directly. Hocus Focus's donut-based inspection
  is not implemented. Only curvature (spacing) and tilt are.

## First-night checklist

1. Rough focus with the Focusing Tools tab.
2. TSX camera: bin 1×1 or 2×2. Expose so every corner has ≥3 unsaturated stars (5–10 s away
   from the Milky Way).
3. Pick a step that makes corner stars about 3× their focused size at both sweep ends; 11 points.
4. Enter the caliper spacing in **Current spacing (mm)**, then Start Sweep.
5. Confirm in the log that the positions read back go up, which confirms the focuser direction.
6. Change the spacing by 1–2 mm (a spacer or the adapter), refocus slightly, enter the new
   spacing, and sweep again. Read **Best spacing**.
7. Keep the sweep frames: **Analyze Folder…** can re-run them after any engine change.
