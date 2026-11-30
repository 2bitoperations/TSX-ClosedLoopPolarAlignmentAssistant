import logging
import os
from typing import List, Optional, Sequence

import numpy as np
from astropy.io import fits
from PyQt6.QtCore import QThread, pyqtSignal

from backfocus_engine import BackfocusEngine, FrameMeasurement, OpticsSettings
from tsx_client import TSXClient

logger = logging.getLogger(__name__)

# A move landing further than this from its target means the focuser didn't do as asked.
MAX_POSITION_ERROR_STEPS = 2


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
                 step: int = 0, points: int = 0, files: Optional[Sequence[str]] = None):
        super().__init__()
        self.tsx = tsx_client
        self.engine = engine
        self.optics = optics
        self.step = int(step)
        self.points = int(points)
        self.files = list(files) if files else None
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

    def _add(self, frame: FrameMeasurement):
        self.frames.append(frame)
        self._say(frame.describe())
        self.point_signal.emit(frame)

    def _finish(self):
        result = self.engine.analyze(self.frames, self.optics)
        if result is None:
            self._say("Could not fit the center and at least two corners. Widen the sweep so every region "
                      "passes through focus, or lengthen the exposure so the corners show stars.", logging.WARNING)
        else:
            for tile, fit in sorted(result.fits.items()):
                logger.info(f"Tile {tile}: best {fit.best_position:.1f}, min HFR {fit.min_hfr:.2f} px, "
                            f"slope {fit.slope_px_per_step:.4f} px/step, R² {fit.r_squared:.3f}, {fit.points} points")
            self._say(result.summary(self.optics.focuser_increases_outward))
        self.result_signal.emit(result)
        return result

    def _analyze_files(self):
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
        return self._move(target - max(self.step, 1)) and self._move(target)

    def _sweep(self):
        start = self.tsx.get_focuser_position()
        if start is None:
            self._say("No focuser connected in TSX.", logging.ERROR)
            return
        start = int(round(start))
        positions = [start + int(round((i - (self.points - 1) / 2) * self.step)) for i in range(self.points)]
        self._say(f"Sweeping {self.points} points from {positions[0]} to {positions[-1]} "
                  f"(step {self.step}) around {start}.")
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
            data, position, pixel = read_frame(self.tsx.fetch_file(fits_path))
            self._add(self.engine.measure_frame(data, position if position is not None else target, pixel))

        result = self._finish()
        if result is not None:
            best = int(round(result.fits[4].best_position))
            self._say(f"Moving the focuser to the center's best focus, {best}.")
            self._approach(best)
        else:
            self._say(f"Returning the focuser to {start}.")
            self._approach(start)
