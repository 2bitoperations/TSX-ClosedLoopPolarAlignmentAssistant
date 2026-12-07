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

## First light, 2026-11-29 (run 1)

C9.25 with the SCT Corrector IV and an ASI2600MM Pro. The frames are in
`backfocus_frames/20261129-203010_run1-M31-bin4/` (git-ignored). The camera was at 4×4 binning
(15.04 µm pixels), 2 s exposures, L filter, pointed at M31. The galaxy's core sat in the center tile.

- The first engine fitted HFR² directly. Points far from focus dominated that fit, and a few
  stray end-of-sweep points (a tile that lost its donuts and kept one small detection) pulled
  the vertices around. TL and R were rejected (the parabola's minimum went below zero), BL had
  R² 0.27, and the answer was −60 steps from 3 corners.
- The fit is now refined in HFR itself (damped Gauss-Newton, Huber loss at 0.3 px), drops up to
  3 points beyond 3 robust σ, and keeps the vertex when the V is sharper than a hyperbola.
  Replaying the same frames, all 9 tiles fit (C R² 0.992) and the answer is **−45.9 steps,
  ≈ −274 µm at 5.97 µm/step**, with the corners spread ±11.6 steps (mean good to ≈ ±6).
- The field is a clean bowl: T/B edges −4/−21 steps, L/R edges −37/−54, corners −34 to −61. That
  is curvature from spacing, not noise.
- The one-run result gives the size of the error in the image plane, not in millimetres of
  spacing. That conversion depends on the corrector's design and needs a second run at a known
  different spacing.

## Run 2, 2026-11-29 21:31 CST: spacing 90.30 mm (caliper)

NGC 7790, 2×2 binning (7.52 µm pixels, 3124×2088), 10 s, L filter, 15 points at 35 steps
(30812–31302) around 31057. Frames: `backfocus_frames/20261129-213126_90.30mm/`. It is in the
spacing history as 90.30 mm, −50.8 steps. The spacing was typed in during the sweep, so the log's
"NOT ENTERED" line at the start is stale.

| Fit | Delta (steps) | µm/step | µm | Notes |
|---|---|---|---|---|
| Full sweep, as logged | −50.8 | 5.95 | −302 | T, B, BR fits bad (R² 0.21–0.81) |
| 30880–31140 only (8 pts) | −51.6 | 5.36 | −277 | every tile R² ≥ 0.95 |
| 30910–31140 only (7 pts) | −48.3 | 5.66 | −273 | every tile R² ≥ 0.98 |
| Run 1 (M31, bin 4), refitted | −45.9 | 5.97 | −274 | |

Trimmed per-region offsets from C (30910–31140): TL −44, T −10, TR −43, L −31, R −28,
BL −48, B −25, BR −58 steps. That is the same bowl as run 1.

**Where things stand:** at 90.30 mm the corners focus about **−50 ± 3 steps (≈ −275 to −300 µm)
from the center**, 5–6× the ±53 µm critical focus zone. Both runs agree. Tilt is small next to
that: about 45 µm left-right and 100 µm top-bottom, and BR is consistently the worst corner.
How many millimetres that is still needs a second spacing.

**The far ends of the sweep are bad at bin 2.** Past about 5–6 px HFR the measured HFR stops growing
(plateaus at 30812–30882) and then collapses (31197–31302, e.g. BR 2.34 at 31197). That looks like
defocused donuts breaking into several small detections in `find_stars()`. Outlier rejection
can't fix that many bad points. Until the detector handles large donuts, keep the sweep to
about ±150 steps: **20 steps × 15 points** (now the default).

## Next session

1. Same target (NGC 7790), bin 2×2, 10 s, step 20, 15 points.
2. Change the spacing by a known amount (a spacer, about +2 mm), enter it in **Current spacing (mm)**
   **before** pressing Start, refocus the center, sweep.
3. The history then has 90.30 mm and the new spacing, and **Best spacing** is the answer. For a
   cross-check, re-run **Analyze Folder…** on both runs' frames.

## Run 3, 2026-11-30 18:53 CST: spacing 85.30 mm (a 5 mm spacer removed)

NGC 7790, bin 2×2, 10 s, L, 15 points at 35 steps around 30082. Frames:
`backfocus_frames/20261130-185350_85.30mm/`. As logged: −18.8 steps. But TR (+9.6) and BR (R² 0.24)
came from the bad far end of the sweep. Refitted on ±140 steps around the center's focus, every
tile has R² ≥ 0.98: **−25.8 steps** (corners TL −18, TR −24, BL −36, BR −26; spread ±7.3).

Also in the folder (not used): two M76 (NGC 650) sweeps at 90.30 mm, 2026-11-29 22:37 and 22:39.
The 2 s one is unusable. The 10 s one has a uniform HFR jump between 30987 and 31022 (seeing,
cloud or a mirror shift) but still gives about −58 steps, the same sign and size as run 2.

### Spacing solution (runs 2 and 3, each refitted on ±140 steps)

| Spacing | Delta (steps) | ±1σ of mean | µm/step |
|---|---|---|---|
| 90.30 mm | −47.1 | 3.0 | 5.69 |
| 85.30 mm | −25.8 | 3.6 | 5.82 |

- Slope −4.3 ± 1.0 steps per mm. Shortening the spacing reduces the error.
- Zero crossing **≈ 79.2 ± 1.7 mm**, about 6 mm shorter than 85.30 (11 mm shorter than the
  original 90.30). That is extrapolated 6 mm beyond the measured range, assuming a straight line.
- At about 5.8 µm/step the ±53 µm CFZ is ±9 steps, so ±2 mm of spacing around the optimum.
- Another 5 mm out (80.30 mm) predicts −4.5 steps (≈ −26 µm), inside the CFZ, and checks the line.
- Using the logged, untrimmed deltas (−50.8 and −18.8) puts the zero at 82.4 mm. The trimmed fits are
  better (every R² ≥ 0.98, against two corners at 0.24–0.9), so 79 is the better estimate.

**The single-run direction wording is wrong for this corrector.** Both runs said "move the sensor
AWAY FROM the corrector", but moving it closer reduced the error. Focuser direction is confirmed
right: the center's focus went from 31053 to 30080 (−973 steps ≈ −5.6 mm in the image plane) when
the sensor moved 5 mm inward. The Hocus Focus/KStars rule (corners focus outward → move towards)
doesn't hold for every reducer. Trust only the two-spacing fit for direction.

**Caliper vs optical:** 79 mm optical against about 90 mm measured is far too large a gap for filter
thickness (+⅓ of the glass thickness) or caliper error. Check which reference faces the Starizona
spec is measured between, and whether the camera's 17.5 mm flange distance was counted correctly.

## Run 4, 2026-11-30 21:32 CST: new layout, CAA ahead of the corrector

Train: C9.25 → SCT-to-M54 → CAA → M54-to-SCT → Starizona → OAG → wheel → camera (the 10 mm
spacer is gone). No spacing was entered. Frames: `backfocus_frames/20261130-213228/`. The sweep
started at 27093, about 80 steps below the center's focus, with step 35. The low end went into
broken-up donuts and every fit failed.

**Focus window (engine change):** `analyze()` now fits only the run of frames around best focus
whose median HFR stays within 2.5× the minimum and keeps growing (`focus_window()`). That
replaces the hand trimming. Replaying every sweep:

| Sweep | Frames fitted | Delta (steps) |
|---|---|---|
| Run 1, M31 bin 4, 90.30 mm | 5/11 | −38.8 |
| Run 2, 90.30 mm | 7/15 | −48.3 (by hand: −47.1) |
| Run 3, 85.30 mm | 7/15 | −28.9 (by hand: −25.8) |
| Run 4, new layout | 8/15 | **+69.2** (+65.5 at 3×), spread ±5.6 |

**The sign flipped:** the corners now focus *after* the center, so this spacing is short of
the optimum. On the old line (−4.3 steps/mm) +67 steps is about 15 mm too short. But moving the
corrector 16.5 mm+ further from the SCT changes its input, which can move the optimum. So solve
the new layout from its own runs (two or more spacings) and use the old line only as a guide.

## Run 5, 2026-11-30 21:40 CST: new layout, "zero spacing" (no spacers; caliper battery dead)

Frames: `backfocus_frames/20261130-214029/`. Step 20, 15 points from 26953 to 27233 around 27093.
The center focused at 27170, so the sweep sat about 80 steps low and the window kept 8 frames
(27093–27233). Every tile has R² ≥ 0.98. **Delta +45.4 steps (±2.8)**: corners TL +37, TR +49,
BL +46, BR +50; edges T +12, B +20, L +30, R +37. A clean bowl, the opposite way round from the
old layout. µm/step came out at 6.81 (5.5–6.0 in the old layout): the corrector sits further from
the SCT, so the image moves more per mirror step. Run 4's +67 came from a poor sweep (step 35, off
focus), and this run replaces it.

Estimate of the spacer to add, from the old layout's slope (only valid if the corrector's
behaviour hasn't changed much):
- in steps: 45.4 / 4.3 ≈ 10.6 mm
- in µm: 309 µm / (4.3 steps/mm × 5.8 µm/step ≈ 25 µm/mm) ≈ 12.4 mm

So about **10–12 mm**. Adding the 10 mm spacer predicts roughly +2 to +9 steps, near or inside
the ±8-step CFZ. That run is also the second point for the new layout's own line.

## Run 6, 2026-11-30 21:55 CST: new layout + 10 mm spacer (entered as 10.00, relative to run 5)

Frames: `backfocus_frames/20261130-215545_10.00mm/`. Step 20, focused first, so the sweep was
centered (C at 28927, start 28893). 10 of 15 frames fitted, every R² ≥ 0.99. **Delta +36.6
steps** (corners TL +23, TR +40, BL +37, BR +46; edges +10 to +24). It barely moves with the
window: +35.4 to +36.6. Focus moved +1757 steps for +10 mm.

**The zero-spacing value is not repeatable.** Runs 4 and 5 (same setup, 8 minutes apart) give
+45, +53 or +69 depending on where the fitted frames end, because the corners' best focus sat at
the end of the sweep. Best guess +55 ± 10. So the 10 mm spacer bought 9–33 steps (0.9–3.3
steps/mm, against 4.3 in the old layout), which is too loose to size the next spacer from.
The new **"Unreliable: …"** log warning flags any sweep where the center's or a corner's best
focus is in the outer 20% of the fitted frames, and says where to start instead. It flags run
5 but not run 6.

Spacing 0 is now a valid entry ("not set" is the bottom of the range), so relative spacings work.

TL is consistently 15–20 steps lower than the other corners (runs 4–6): about 100 µm of tilt
toward TL. Deal with it after the spacing.

### Sweep width: 15 points at 14 steps (±98), from 2026-11-30

In this layout the focus window (HFR ≤ 2.5× minimum) reaches about 75 steps either side of each
region's own focus (minimum HFR ~1.5 px, slope ~0.045 px/step at bin 2). With the corners up to
~40 steps past the center, the usable frames run from about C−75 to C+115. At step 20 (±140),
run 6 used 10 of 15 frames. At step 14 (±98) nearly all of them should land in the window. The
corners' focus stays out of the outer 20% if the start is within about ±35 steps of the
center's focus (runs 5 and 6 started 77 and 34 steps low). Narrow it further as the delta
shrinks toward zero.

## Run 7, 2026-11-30 22:13 CST: new layout + 20 mm spacer

Frames: `backfocus_frames/20261130-221353_20.00mm/`. Step 14, 15 points, 30395–30591 around 30493,
and all 15 frames fitted. Delta **+21.4 steps**, corners TL +11, TR +35, BL +7, BR +33 (R² 0.92–0.95).

**This sweep's steps moved focus about half as much as before.** The center's slope was 0.021 px/step,
against 0.048 in run 6, so the V never got past 1.9× its minimum. Large moves still look like
about 6 µm/step: +10 mm of spacing needed +1757 and then +1600 steps of refocus. So it's the small
moves that come up short (mirror-drive slack or windup). The first three frames (30395–30423)
also sat at the same focus: the 14-step approach didn't take up the slack.

So deltas in steps can't be compared between runs. The app's step-based fit said 34.1 mm.
Microns (each run's steps × its own V-curve µm/step) cancel this:

| Spacer | Delta | µm/step | µm |
|---|---|---|---|
| 0 mm (run 5, flagged) | +45.4 | 6.81 | +309 |
| +10 mm (run 6) | +36.6 | 5.43 | +199 |
| +20 mm (run 7) | +21.4 | 2.49 | +53 |

Runs 6+7: −14.6 µm/mm, zero at **23.7 mm**. All three: −12.8 µm/mm, zero at 24.6 mm. Run 7's
µm/step comes from a shallow V (±20%), so call it **24 ± 1.5 mm**. The ±53 µm CFZ is about ±4 mm of
spacing, so 20 mm sits right at the edge and 24 mm is centered.

Tilt is the next limit: the right-hand corners focus about 25 steps (≈ 65 µm) later than the left.
At 24 mm the corners should sit at about ±30 µm, inside the CFZ.

Changes: `optimal_spacing()` fits microns when every run has them. The sweep approaches from at
least 100 steps below (`MIN_APPROACH_STEPS`). Default step 18 (15 points, ±126), so the V
reaches its sides now that a step moves less than it used to.

## Run 8, 2026-11-30 22:32 CST: new layout + 25 mm (20 + 5) — spacing done

Frames: `backfocus_frames/20261130-223217_25.00mm/`. Step 14 (the app hadn't been restarted, so it ran
the run-7 code). Started 65 steps below the center's focus. 10 of 15 frames fitted, R² 0.93–0.99.
**Delta −2.7 steps = −13 µm, inside the ±53 µm CFZ.** Dropping the low frames moves it to −22 or
−28 µm, still well inside. The V was back to its normal slope (C 0.049 px/step), so run 7's shallow V
didn't repeat.

Micron fit over the three recorded runs (10, 20, 25 mm): −14.2 µm/mm, **zero at 23.9 mm**, residuals
within 3 µm. 25 mm is 1 mm long, which costs about 14 µm. Not worth chasing.

**Tilt is now the main error.** Corners vs C: TL +32, TR −23, BL −4, **BR −59 µm**. That's a
diagonal of about 90 µm from TL to BR (L-R +48, T-B +35). BR alone sits at the CFZ edge.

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
2. TSX camera: bin 2×2 (at 4×4 the focused HFR is under 1 px and the V's bottom is undersampled).
   Expose so every corner has ≥10 unsaturated stars (5–10 s). Point at a rich star field with no
   galaxy or nebula in the center tile.
3. Pick a step that makes corner stars about 3× their focused size at both sweep ends. The C9.25
   moves about 6 µm per step, so 15 points at 35 steps (±245 steps, ±1.5 mm) works.
4. Enter the caliper spacing in **Current spacing (mm)**, then Start Sweep.
5. Confirm in the log that the positions read back go up, which confirms the focuser direction.
6. Change the spacing by 1–2 mm (a spacer or the adapter), refocus slightly, enter the new
   spacing, and sweep again. Read **Best spacing**.
7. Each sweep's frames are copied to `backfocus_frames/<time>_<spacing>mm/`, so **Analyze
   Folder…** can re-run them after any engine change. The log records the settings, the camera
   header, every tile's fit (offset from C, R², dropped points or why it was rejected), and the
   spacing fit once the history has two spacings.
