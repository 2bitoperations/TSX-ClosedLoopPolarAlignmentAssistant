import logging
import os
import shutil
from datetime import datetime
from typing import List, Optional, Sequence

import numpy as np
from astropy.io import fits
from PyQt6.QtCore import QThread, pyqtSignal

from backfocus_engine import (CENTER, CORNERS, TILE_NAMES, BackfocusEngine, FrameMeasurement, OpticsSettings,
                              critical_focus_zone_microns)
from tsx_client import TSXClient

logger = logging.getLogger(__name__)

# Before the first frame the focuser goes at least this far below it and comes back up, to take up
# the slack in an SCT's mirror drive. A 14-step approach left the first three frames of the
# 2026-11-30 22:13 sweep at the same focus.
MIN_APPROACH_STEPS = 100
# A move landing further than this from its target means the focuser didn't do as asked.
MAX_POSITION_ERROR_STEPS = 2
# Each live sweep's frames are copied here, one folder per run, for Analyze Folder... later.
FRAMES_DIR = "backfocus_frames"
# A region's best focus inside this fraction of either end of the fitted frames is too close to call.
EDGE_MARGIN_FRACTION = 0.2
HEADER_KEYS = ("OBJECT", "FILTER", "XBINNING", "YBINNING", "XPIXSZ", "NAXIS1", "NAXIS2", "EXPTIME", "CCD-TEMP",
               "DATE-OBS")


def read_frame(local_path: str):
    """Pixels, the focuser position (FOCPOS) and binned pixel size (XPIXSZ) from a FITS file."""
    with fits.open(local_path) as hdul:
        header = hdul[0].header
        data = hdul[0].data
    position = header.get("FOCPOS")
    pixel = header.get("XPIXSZ")
    return (np.asarray(data, dtype=np.float32),
            None if position is None else float(position),
            None if pixel is None else float(pixel))


def describe_header(local_path: str) -> str:
    """The camera settings that matter for a sweep, from a frame's FITS header."""
    header = fits.getheader(local_path)
    return ", ".join(f"{key}={header.get(key)}" for key in HEADER_KEYS if header.get(key) is not None)


class BackfocusController(QThread):
    """
    Sweeps the focuser through focus and measures each frame, or re-measures a
    folder of frames from an earlier sweep. Emits each frame's measurement as
    it lands and the analysis at the end.
    """
    log_signal = pyqtSignal(str)
    point_signal = pyqtSignal(object)  # FrameMeasurement
    result_signal = pyqtSignal(object)  # BackfocusResult, or None if the curves couldn't be fitted
    finished_signal = pyqtSignal()

    def __init__(self, tsx_client: Optional[TSXClient], engine: BackfocusEngine, optics: OpticsSettings,
                 step: int = 0, points: int = 0, files: Optional[Sequence[str]] = None,
                 spacing_mm: Optional[float] = None, frames_dir: Optional[str] = FRAMES_DIR):
        super().__init__()
        self.tsx = tsx_client
        self.engine = engine
        self.optics = optics
        self.step = int(step)
        self.points = int(points)
        self.files = list(files) if files else None
        self.spacing_mm = None if spacing_mm is None else float(spacing_mm)  # None: not entered; 0 is valid
        self.frames_dir = frames_dir
        self.run_dir: Optional[str] = None
        self.running = False
        self.frames: List[FrameMeasurement] = []

    def stop(self):
        self.running = False

    def _say(self, message: str, level=logging.INFO):
        logger.log(level, message)
        self.log_signal.emit(message)

    def run(self):
        self.running = True
        self.frames = []
        try:
            if self.files:
                self._analyze_files()
            else:
                self._sweep()
        except Exception as e:
            logger.exception("Backfocus run failed")
            self.log_signal.emit(f"Error: {e}")
        finally:
            self.running = False
            self.finished_signal.emit()

    def _log_settings(self):
        o = self.optics
        spacing = (f"{self.spacing_mm:.2f} mm" if self.spacing_mm is not None
                   else "NOT ENTERED (run won't join the history)")
        mps = f"{o.microns_per_step:.3f} entered" if o.microns_per_step else "auto (V-curve slope)"
        self._say(f"Settings: spacing {spacing}; f/{o.focal_ratio:.2f}; obstruction {o.central_obstruction:.2f}; "
                  f"µm/step {mps}; higher position = outward: {o.focuser_increases_outward}; "
                  f"CFZ ±{critical_focus_zone_microns(o.focal_ratio):.0f} µm.")
        if self.spacing_mm is None:
            self._say("Spacing not set: enter the measured spacing so this run can be used to solve for the best "
                      "spacing.", logging.WARNING)

    def _keep_frame(self, local_path: str):
        """Copies a frame into this run's folder; /tmp doesn't survive a reboot."""
        if not self.frames_dir:
            return
        if self.run_dir is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            label = f"_{self.spacing_mm:.2f}mm" if self.spacing_mm is not None else ""
            self.run_dir = os.path.abspath(os.path.join(self.frames_dir, stamp + label))
            os.makedirs(self.run_dir, exist_ok=True)
            self._say(f"Saving this sweep's frames to {self.run_dir}")
        try:
            shutil.copy2(local_path, self.run_dir)
        except OSError as e:
            self._say(f"Could not save {local_path}: {e}", logging.WARNING)

    def _add(self, frame: FrameMeasurement):
        self.frames.append(frame)
        self._say(frame.describe())
        self.point_signal.emit(frame)

    def _finish(self):
        result = self.engine.analyze(self.frames, self.optics)
        if result is None:
            _, rejected = self.engine.fit_tiles(self.engine.focus_window(self.frames))
            for tile, reason in sorted(rejected.items()):
                logger.info(f"Tile {TILE_NAMES[tile]}: no fit, {reason}")
            self._say("Could not fit the center and at least two corners. Widen the sweep so every region "
                      "passes through focus, or lengthen the exposure so the corners show stars.", logging.WARNING)
        else:
            self._log_fits(result)
            self._say(result.summary(self.optics.focuser_increases_outward))
        self.result_signal.emit(result)
        return result

    def _log_fits(self, result):
        if result.window:
            self._say(f"Fitted {result.frames_used} of {result.frames_total} frames, {result.window[0]:.0f} to "
                      f"{result.window[1]:.0f}; the rest were too far from focus to measure.")
        center = result.fits[CENTER].best_position
        mps = result.microns_per_step
        for tile in range(9):
            fit = result.fits.get(tile)
            if fit is None:
                logger.info(f"Tile {TILE_NAMES[tile]:2s}: no fit, {result.rejected.get(tile, 'unknown')}")
                continue
            offset = fit.best_position - center
            microns = "" if mps is None else f" = {offset * mps:+.0f} µm"
            dropped = f", dropped {', '.join(f'{p:.0f}' for p in fit.dropped)}" if fit.dropped else ""
            logger.info(f"Tile {TILE_NAMES[tile]:2s}: best {fit.best_position:.1f} ({offset:+.1f} steps{microns} vs C), "
                        f"min HFR {fit.min_hfr:.2f} px, slope {fit.slope_px_per_step:.4f} px/step, "
                        f"R² {fit.r_squared:.3f}, {fit.points} points{dropped}")
        corners = [result.fits[t].best_position - center for t in CORNERS if t in result.fits]
        spread = float(np.std(corners, ddof=1)) if len(corners) > 1 else float("nan")
        self._say(f"Corners used: {len(corners)} of 4; their offsets from C spread ±{spread:.1f} steps "
                  f"(1σ), so the mean is good to about ±{spread / np.sqrt(len(corners)):.1f} steps.")
        self._warn_if_off_center(result)
        spacing = "not set" if self.spacing_mm is None else f"{self.spacing_mm:.2f} mm"
        self._say(f"Run summary: spacing {spacing}, delta {result.delta_steps:+.1f} steps"
                  + ("" if result.delta_microns is None else f", {result.delta_microns:+.0f} µm"))

    def _warn_if_off_center(self, result):
        """
        A region whose best focus sits near the end of the fitted frames has only one side of
        its V measured, and its offset then depends on where the sweep stopped (2026-11-30:
        the same setup gave +45, +53 or +69 steps). Say so, and where to start instead.
        """
        if not result.window:
            return
        low, high = result.window
        margin = EDGE_MARGIN_FRACTION * (high - low)
        near_edge = [TILE_NAMES[t] for t in (CENTER,) + CORNERS
                     if t in result.fits and not (low + margin <= result.fits[t].best_position <= high - margin)]
        if near_edge:
            middle = result.fits[CENTER].best_position + result.delta_steps / 2.0
            self._say(f"Unreliable: best focus for {', '.join(near_edge)} is at the end of the fitted frames "
                      f"({low:.0f}-{high:.0f}), so this delta depends on where the sweep stopped. Sweep again "
                      f"starting at {middle:.0f}, halfway between the center's and the corners' focus.",
                      logging.WARNING)

    def _analyze_files(self):
        self._log_settings()
        self._say(f"Analyzing {len(self.files)} frames from {os.path.dirname(os.path.abspath(self.files[0]))}")
        self._say(f"Camera: {describe_header(self.files[0])}")
        measured = []
        for path in self.files:
            if not self.running:
                return
            data, position, pixel = read_frame(path)
            if position is None:
                self._say(f"Skipping {os.path.basename(path)}: no FOCPOS in its header.", logging.WARNING)
                continue
            measured.append(self.engine.measure_frame(data, position, pixel))
        for frame in sorted(measured, key=lambda f: f.position):
            self._add(frame)
        self._finish()

    def _move(self, target: int) -> bool:
        landed = self.tsx.move_focuser_to(target)
        if landed is None:
            self._say(f"Focuser move to {target} failed.", logging.ERROR)
            return False
        if abs(landed - target) > MAX_POSITION_ERROR_STEPS:
            self._say(f"Focuser asked for {target} but reports {landed:.0f}.", logging.ERROR)
            return False
        return True

    def _approach(self, target: int) -> bool:
        """Every move ends going outward, so backlash is taken up the same way each time."""
        return self._move(target - max(self.step, MIN_APPROACH_STEPS)) and self._move(target)

    def _sweep(self):
        start = self.tsx.get_focuser_position()
        if start is None:
            self._say("No focuser connected in TSX.", logging.ERROR)
            return
        start = int(round(start))
        positions = [start + int(round((i - (self.points - 1) / 2) * self.step)) for i in range(self.points)]
        self._say(f"Sweeping {self.points} points from {positions[0]} to {positions[-1]} "
                  f"(step {self.step}) around {start}.")
        self._log_settings()
        self.tsx.clear_subframe()

        if not self._approach(positions[0]):
            return
        for index, target in enumerate(positions):
            if not self.running:
                self._say("Stopped. Returning the focuser to where it started.")
                self._approach(start)
                return
            if index > 0 and not self._move(target):
                self._approach(start)
                return
            fits_path = self.tsx.capture_image()
            if not fits_path:
                self._say(f"Capture failed at {target}; skipping that point.", logging.WARNING)
                continue
            local_path = self.tsx.fetch_file(fits_path)
            if index == 0:
                self._say(f"Camera: {describe_header(local_path)}")
            self._keep_frame(local_path)
            data, position, pixel = read_frame(local_path)
            self._add(self.engine.measure_frame(data, position if position is not None else target, pixel))

        result = self._finish()
        if result is not None:
            best = result.fits[4].best_position
            self._say(f"Center's best focus was {best:.0f} ({best - start:+.0f} from the start); "
                      f"returning the focuser to where it started, {start}.")
        else:
            self._say(f"Returning the focuser to where it started, {start}.")
        if self._approach(start):
            landed = self.tsx.get_focuser_position()
            self._say(f"Focuser back at {landed:.0f}." if landed is not None else "Focuser position unknown.")
