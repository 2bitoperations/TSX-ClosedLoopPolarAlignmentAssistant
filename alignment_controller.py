from PyQt6.QtCore import QThread, pyqtSignal
from tsx_client import TSXClient
from math_engine import MathEngine, Observation, PolarError, Site, ARCMIN_PER_RADIAN, POOR_GEOMETRY_CONDITION
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional
import logging
import numpy as np
import time

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_DEG = 30.0
MIN_SWEEP_DEG = 10.0
MAX_SWEEP_DEG = 90.0

# Jogs have been measured running about 5% short. Less than half the commanded
# sweep means the mount did not move as asked, and the fit cannot be trusted.
MIN_SWEEP_FRACTION = 0.5

# A retry jog to clear an obstruction such as a tree branch.
RETRY_JOG_DEG = 2.0


@dataclass(frozen=True)
class Measurement:
    observation: Observation
    vector: np.ndarray

    @property
    def utc_mid(self) -> datetime:
        return self.observation.utc_mid


class AlignmentController(QThread):
    # Signals for UI updates
    log_signal = pyqtSignal(str)
    instruction_signal = pyqtSignal(str, bool) # text, is_error
    status_signal = pyqtSignal(str, bool)
    graph_update_signal = pyqtSignal(float, float) # az_err, alt_err
    finished_signal = pyqtSignal()

    def __init__(self, tsx_client: TSXClient, config_manager, math_engine: MathEngine):
        super().__init__()
        self.tsx = tsx_client
        self.config = config_manager
        self.math_engine = math_engine

        self.running = False
        self.phase = 0
        self.site: Optional[Site] = None
        self.start_dec = 0.0
        self.measurements: List[Measurement] = []
        self.mount_axis: Optional[np.ndarray] = None

    def run(self):
        self.running = True
        try:
            self._run_sequence()
        except Exception as e:
            logger.exception("Alignment sequence failed")
            self.instruction_signal.emit(f"Error: {e}", True)
        finally:
            self.running = False
            self.finished_signal.emit()

    def _run_sequence(self):
        logger.info("Ensuring full frame capture for Polar Alignment...")
        self.tsx.clear_subframe()

        logger.info("Ensuring mount is tracking at sidereal rate...")
        if not self.tsx.set_tracking(True):
            self.instruction_signal.emit("Error: Could not enable tracking.", True)
            return

        logger.info("Starting Rotational Calibration (Phase 1)...")
        self.instruction_signal.emit("Phase 1: Rotational Calibration...", False)
        if not self._run_phase_1() or not self.running:
            return

        logger.info("Starting Math Engine (Phase 2)...")
        self.instruction_signal.emit("Calculating Mechanical Axis...", False)
        if not self._run_phase_2() or not self.running:
            return

        logger.info("Starting Closed-Loop Refresh (Phase 3)...")
        self._run_phase_3()

    def stop(self):
        self.running = False
        logger.info("Stopping alignment sequence...")

    def _capture_and_solve(self, attempt_limit=3) -> Optional[Measurement]:
        for attempt in range(attempt_limit):
            if not self.running: return None

            # We use the current TSX GUI settings for exposure time, binning, etc.
            fits_path = self.tsx.capture_image()
            if not fits_path:
                logger.warning(f"Capture failed (Attempt {attempt+1}/{attempt_limit})")
                time.sleep(1)
                continue

            scale_hint = self.config.get("image_scale", None)
            solve_result = self.tsx.plate_solve(fits_path, scale_hint=scale_hint)
            if solve_result:
                return self._to_measurement(fits_path, solve_result)

            logger.warning(f"Plate solve failed (Attempt {attempt+1}/{attempt_limit})")
            # Fault tolerance: Rotate slightly and retry if in phase 1. Any RA
            # rotation stays on the same circle, so this does not disturb the fit.
            if self.phase == 1 and self.site and attempt < attempt_limit - 1:
                logger.info(f"Jogging {RETRY_JOG_DEG} degrees RA to clear potential obstruction before retry...")
                self._rotate_ra_axis(RETRY_JOG_DEG)
            time.sleep(1)

        return None

    def _to_measurement(self, fits_path: str, solve_result: dict) -> Optional[Measurement]:
        exposure = self.tsx.get_exposure_info(fits_path)
        if exposure is None:
            logger.error("Could not read the frame's time and site from its FITS header.")
            return None

        self.site = Site(exposure.latitude_deg, exposure.longitude_deg, exposure.elevation_m)
        observation = Observation(solve_result['ra'] * 15.0, solve_result['dec'], exposure.utc_mid)
        return Measurement(observation, self.math_engine.observed_vector(observation, self.site))

    def _rotate_ra_axis(self, axis_rotation_deg: float) -> bool:
        return self.tsx.jog_ra(self.math_engine.jog_arcmin(axis_rotation_deg, self.start_dec))

    def _run_phase_1(self) -> bool:
        self.phase = 1
        self.measurements = []

        sweep_deg = float(self.config.get("sweep_deg", DEFAULT_SWEEP_DEG))
        if not MIN_SWEEP_DEG <= sweep_deg <= MAX_SWEEP_DEG:
            self.instruction_signal.emit(
                f"Error: Sweep must be {MIN_SWEEP_DEG:.0f}-{MAX_SWEEP_DEG:.0f}°, got {sweep_deg:.1f}°.", True)
            return False

        # Prove the whole chain works, and learn Dec for scaling the Jogs, before
        # anything moves. Nothing below this point runs if capture, solve, or the
        # FITS header fail.
        self.instruction_signal.emit("Checking camera and plate solve before moving...", False)
        start = self._capture_and_solve()
        if not start:
            logger.error("Pre-flight capture/solve failed. Mount was not moved.")
            self.instruction_signal.emit("Error: Pre-flight solve failed. Mount not moved. See log.", True)
            return False
        self.start_dec = start.observation.dec_j2000_deg
        logger.info(f"Site: lat {self.site.latitude_deg:.4f}°, lon {self.site.longitude_deg:.4f}°, "
                    f"elevation {self.site.elevation_m:.0f} m")

        # Bound the 3-point sweep around the current start position.
        half_sweep = sweep_deg / 2.0
        logger.info(f"Rotating RA axis {-half_sweep} degrees to start bounded sweep...")
        self.instruction_signal.emit("Slewing to start position...", False)
        if not self._rotate_ra_axis(-half_sweep):
            logger.error("Initial slew failed. Aborting Phase 1.")
            self.instruction_signal.emit("Error: Mount slew failed.", True)
            return False
        time.sleep(2)

        # Across the sweep for P2, then back to where we started for P3.
        slew_offsets = [sweep_deg, -half_sweep]

        for i in range(3):
            if not self.running: return False

            logger.info(f"Phase 1: Taking point {i+1} of 3...")
            self.instruction_signal.emit(f"Capturing and solving point {i+1}/3...", False)

            measurement = self._capture_and_solve()
            if not measurement:
                logger.error(f"Failed to capture/solve point {i+1}. Aborting Phase 1.")
                self.instruction_signal.emit("Error: Plate solve failed. See log.", True)
                return False

            self.measurements.append(measurement)
            logger.info(f"Point {i+1} saved: {self._describe(measurement)}")

            if i < 2:
                offset_deg = slew_offsets[i]
                logger.info(f"Rotating RA axis {offset_deg} degrees for next point...")
                self.instruction_signal.emit("Slewing mount...", False)
                if not self._rotate_ra_axis(offset_deg):
                    logger.error("Slew failed. Aborting Phase 1.")
                    self.instruction_signal.emit("Error: Mount slew failed.", True)
                    return False
                time.sleep(2)

        return True

    def _describe(self, measurement: Measurement) -> str:
        observation = measurement.observation
        return (f"RA {observation.ra_j2000_deg:.6f}°, Dec {observation.dec_j2000_deg:.6f}° (J2000), "
                f"UTC {observation.utc_mid.isoformat()}")

    def _run_phase_2(self) -> bool:
        self.phase = 2
        vectors = [m.vector for m in self.measurements]
        try:
            self.mount_axis = self.math_engine.fit_mount_axis(vectors, self.site)
        except ValueError as e:
            logger.error(f"Math Engine Error: {e}")
            self.instruction_signal.emit("Error: Could not calculate axis.", True)
            return False

        commanded = float(self.config.get("sweep_deg", DEFAULT_SWEEP_DEG))
        swept = self.math_engine.swept_angle_deg(vectors, self.mount_axis)
        logger.info(f"Measured RA axis sweep: {swept:.2f} degrees (commanded {commanded:.2f}).")
        if swept < commanded * MIN_SWEEP_FRACTION:
            logger.error(f"Mount swept only {swept:.2f} of {commanded:.2f} degrees. The fit is not usable.")
            self.instruction_signal.emit(f"Error: Mount swept only {swept:.1f}° of {commanded:.1f}°.", True)
            return False

        error = self.math_engine.polar_error(self.mount_axis, self.site)
        logger.info(f"Mechanical Axis calculated: {self._describe_error(error)}")
        return True

    def _describe_error(self, error: PolarError) -> str:
        return (f"alt {error.alt_arcmin:+.2f}', az {error.az_arcmin:+.2f}' on sky "
                f"({error.mount_az_arcmin:+.2f}' mount rotation), total {error.total_arcmin:.2f}'")

    def _run_phase_3(self):
        self.phase = 3

        az_turn_rate = self.config.get("azimuth_arcmin_per_turn")
        alt_turn_rate = self.config.get("altitude_arcmin_per_turn")
        reference = self.measurements[-1]

        while self.running:
            self.status_signal.emit("Capturing & Solving...", False)
            measurement = self._capture_and_solve(attempt_limit=1)
            if not measurement:
                logger.warning("Phase 3 update missed due to capture/solve failure.")
                self.status_signal.emit("Solve failed (shake/clouds). Retrying...", True)
                time.sleep(2)
                continue

            error, condition = self._current_error(reference, measurement)
            logger.info(f"Phase 3: {self._describe(measurement)}; {self._describe_error(error)}; "
                        f"condition {condition:.1f}")

            if condition > POOR_GEOMETRY_CONDITION:
                self.status_signal.emit("Poor pointing for adjustments: alt and az look alike here", True)
            else:
                self.status_signal.emit("Idle", False)

            self.graph_update_signal.emit(error.az_arcmin, error.alt_arcmin)
            self.instruction_signal.emit(self._format_instructions(error, az_turn_rate, alt_turn_rate), False)

            # Pause briefly before next cycle
            time.sleep(1)

    def _current_error(self, reference: Measurement, measurement: Measurement):
        """
        Compares where tracking alone would have put the scope with where it is.
        Any difference is the user's knob adjustment, which moves the mount axis
        along with the pointing.
        """
        elapsed = (measurement.utc_mid - reference.utc_mid).total_seconds()
        predicted = self.math_engine.tracked_vector(reference.vector, self.mount_axis, elapsed)
        alt_rad, az_rad, condition = self.math_engine.knob_rotation(predicted, measurement.vector, self.site)
        logger.debug(f"Knob rotation since fit: alt {alt_rad * ARCMIN_PER_RADIAN:+.2f}', "
                     f"az {az_rad * ARCMIN_PER_RADIAN:+.2f}'")
        adjusted_axis = self.math_engine.apply_knob_rotation(self.mount_axis, alt_rad, az_rad, self.site)
        return self.math_engine.polar_error(adjusted_axis, self.site), condition

    def _format_instructions(self, error: PolarError, az_rate: float, alt_rate: float) -> str:
        # A positive error means the axis is above or east of the pole. Azimuth
        # is the mount's own rotation, which is what the knob turns.
        alt_dir = "Lower" if error.alt_arcmin > 0 else "Raise"
        az_dir = "West" if error.mount_az_arcmin > 0 else "East"

        alt_val = abs(error.alt_arcmin)
        az_val = abs(error.mount_az_arcmin)

        # Convert to degrees and arcminutes
        az_deg = int(az_val // 60)
        az_min = az_val % 60

        alt_deg = int(alt_val // 60)
        alt_min = alt_val % 60

        inst = f"{alt_dir} {alt_deg}° {alt_min:.1f}'\n"
        if alt_rate:
            turns = alt_val / alt_rate
            inst += f"(Turn altitude screw {turns:.2f} turns)\n\n"
        else:
            inst += "\n"

        inst += f"{az_dir} {az_deg}° {az_min:.1f}'\n"
        if az_rate:
            turns = az_val / az_rate
            inst += f"(Turn azimuth screw {turns:.2f} turns)"

        return inst.strip()
