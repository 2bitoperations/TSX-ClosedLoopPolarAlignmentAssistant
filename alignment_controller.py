from PyQt6.QtCore import QThread, pyqtSignal
from astropy.io import fits
from tsx_client import ExposureInfo, MountState, TSXClient
from frame_quality_engine import FrameQuality, FrameQualityEngine
from math_engine import (MathEngine, Observation, PolarError, Site, ARCMIN_PER_RADIAN, MAX_JOG_ABS_DEC_DEG,
                         MIN_AXIS_DISTANCE_DEG, POOR_GEOMETRY_CONDITION)
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional
import logging
import os
import numpy as np
import time

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_DEG = 30.0
MIN_SWEEP_DEG = 10.0
MAX_SWEEP_DEG = 90.0

# Jogs have been measured running about 5% short. Less than half the commanded
# sweep means the mount did not move as asked, and the fit cannot be trusted.
MIN_SWEEP_FRACTION = 0.5

# The mount's reported RA must change by about the commanded rotation. More
# than this means TSX's on-sky to axis conversion went wrong.
MAX_JOG_FRACTION = 1.5

# A retry jog to clear an obstruction such as a tree branch.
RETRY_JOG_DEG = 2.0


@dataclass(frozen=True)
class Measurement:
    observation: Observation
    vector: np.ndarray
    exposure: Optional[ExposureInfo] = None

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

    def __init__(self, tsx_client: TSXClient, config_manager, math_engine: MathEngine,
                 frame_quality_engine: Optional[FrameQualityEngine] = None,
                 solver=None):
        super().__init__()
        self.tsx = tsx_client
        self.config = config_manager
        self.math_engine = math_engine
        self.frame_quality_engine = frame_quality_engine or FrameQualityEngine()
        # When set, frames are solved on this computer (AstapClient or
        # AstrometryClient), which can be killed, instead of with TSX's Image
        # Link, which can't.
        self.solver = solver
        self.last_solution: Optional[dict] = None

        self.running = False
        self.phase = 0
        self.site: Optional[Site] = None
        self.jog_dec = 0.0  # The Dec the mount reports, which TSX uses to size Jogs
        self.start_beyond_pole: Optional[bool] = None
        self.last_jog_error: Optional[str] = None
        self.last_frame_shaky = False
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

    def _wait_for_tsx(self) -> bool:
        """TSX can't cancel a plate solve, so all we can do is wait for it to finish."""
        logger.warning("TSX is still running an earlier command (usually a plate solve). Waiting for it...")
        self.status_signal.emit("TSX is still solving the last frame (it can't be cancelled). Waiting...", True)
        if self.tsx.wait_until_idle(should_continue=lambda: self.running):
            return True
        if self.running:
            self.instruction_signal.emit("Error: TSX stopped responding. Restart TheSkyX, then Start again.", True)
            self.running = False
        return False

    def _frame_quality(self, local_path: str) -> Optional[FrameQuality]:
        try:
            data = fits.getdata(local_path)
        except (OSError, ValueError, TypeError) as e:
            logger.warning(f"Could not load {local_path} to check star shapes: {e}")
            return None
        return self.frame_quality_engine.measure(data)

    def _capture_and_solve(self, attempt_limit=3) -> Optional[Measurement]:
        self.last_frame_shaky = False
        for attempt in range(attempt_limit):
            if not self.running: return None
            if self.tsx.is_stuck and not self._wait_for_tsx():
                return None

            # We use the current TSX GUI settings for exposure time, binning, etc.
            fits_path = self.tsx.capture_image()
            if not fits_path:
                logger.warning(f"Capture failed (Attempt {attempt+1}/{attempt_limit})")
                time.sleep(1)
                continue

            # Trailed stars can keep All Sky Image Link busy for minutes, during
            # which TSX can't be cancelled or given any other command.
            local_path = self.tsx.fetch_file(fits_path)
            quality = self._frame_quality(local_path)
            if quality is not None:
                logger.info(f"Frame {os.path.basename(fits_path)}: {quality.describe()}")
                if quality.is_shaky:
                    self.last_frame_shaky = True
                    logger.warning(f"Stars trailed or too few, not plate solving (Attempt {attempt+1}/{attempt_limit})")
                    self.status_signal.emit("Stars trailed: waiting for the mount to settle...", True)
                    time.sleep(1)
                    continue
            self.last_frame_shaky = False

            solve_result = self._solve(fits_path, local_path)
            if solve_result:
                self.last_solution = solve_result
                return self._to_measurement(local_path, solve_result)

            logger.warning(f"Plate solve failed (Attempt {attempt+1}/{attempt_limit})")
            if self.tsx.is_stuck:
                # Don't move the mount while TSX may still be solving.
                if not self._wait_for_tsx():
                    return None
            # Fault tolerance: Rotate slightly and retry if in phase 1. Any RA
            # rotation stays on the same circle, so this does not disturb the fit.
            elif self.phase == 1 and self.site and attempt < attempt_limit - 1:
                logger.info(f"Jogging {RETRY_JOG_DEG} degrees RA to clear potential obstruction before retry...")
                if not self._rotate_ra_axis(RETRY_JOG_DEG):
                    return None
            time.sleep(1)

        return None

    def _solve(self, fits_path: str, local_path: str) -> Optional[dict]:
        scale_hint = self.config.get("image_scale", None)
        if self.solver is None:
            return self.tsx.plate_solve(fits_path, scale_hint=scale_hint)

        if self.last_solution is not None:
            scale_hint = self.last_solution["scale"]
        fov_deg = self._fov_deg(local_path, scale_hint)
        # In Phase 3 the scope is within a knob turn of the last solve. Phase 1
        # sweeps and a first frame are solved blind; the header RA/Dec come
        # from the mount and can be 10° off when it isn't synced.
        if self.phase == 3 and self.last_solution is not None:
            hint = (self.last_solution["ra"] * 15.0, self.last_solution["dec"])
            result = self.solver.plate_solve(local_path, scale_hint=scale_hint, position_hint=hint,
                                             fov_deg=fov_deg)
            if result:
                return result
            logger.warning("Nothing found near the last position; trying a blind solve.")
        return self.solver.plate_solve(local_path, scale_hint=scale_hint, fov_deg=fov_deg)

    def _fov_deg(self, local_path: str, scale_arcsec: Optional[float]) -> Optional[float]:
        """ASTAP's -fov is the image height in degrees."""
        if not scale_arcsec:
            return None
        try:
            height = int(fits.getheader(local_path)["NAXIS2"])
        except (OSError, KeyError, ValueError, TypeError):
            return None
        return scale_arcsec * height / 3600.0

    def _to_measurement(self, local_path: str, solve_result: dict) -> Optional[Measurement]:
        exposure = self.tsx.read_exposure_info(local_path)
        if exposure is None:
            logger.error("Could not read the frame's time and site from its FITS header.")
            return None

        self.site = Site(exposure.latitude_deg, exposure.longitude_deg, exposure.elevation_m)
        observation = Observation(solve_result['ra'] * 15.0, solve_result['dec'], exposure.utc_mid)
        return Measurement(observation, self.math_engine.observed_vector(observation, self.site), exposure)

    def _rotate_ra_axis(self, axis_rotation_deg: float) -> bool:
        """Jogs, then checks with the mount's own RA that it rotated by about what was asked."""
        self.last_jog_error = None
        before = self.tsx.get_mount_state()
        arcmin = self.math_engine.jog_arcmin(axis_rotation_deg, self.jog_dec)
        if not self.tsx.jog_ra(arcmin):
            self.last_jog_error = "Mount slew failed."
            return False
        after = self.tsx.get_mount_state()
        if before is None or after is None:
            self.last_jog_error = "Could not read the mount's position to check the slew."
            logger.error(self.last_jog_error)
            return False

        moved_deg = ((after.ra_hours - before.ra_hours) * 15.0 + 180.0) % 360.0 - 180.0
        logger.info(f"Jog for {axis_rotation_deg:+.2f}° of RA axis ({arcmin:+.2f}' on sky at mount Dec "
                    f"{self.jog_dec:.4f}°): mount RA moved {moved_deg:+.3f}°; now {after.describe()}")
        fraction = abs(moved_deg) / abs(axis_rotation_deg)
        if not MIN_SWEEP_FRACTION <= fraction <= MAX_JOG_FRACTION:
            self.last_jog_error = (f"Mount moved {abs(moved_deg):.1f}° of the {abs(axis_rotation_deg):.1f}° asked. "
                                   f"Check mount limits and that it is connected and unparked.")
            logger.error(self.last_jog_error)
            return False
        if after.in_limit:
            self.last_jog_error = "The mount reports it is at a slew limit."
            logger.error(self.last_jog_error)
            return False
        return True

    def _check_pier_side(self, measurement: Measurement) -> bool:
        side = measurement.exposure.beyond_pole if measurement.exposure else None
        if side is None or self.start_beyond_pole is None or side == self.start_beyond_pole:
            return True
        logger.error("The mount changed pier side during the sweep (FITS BTP changed).")
        self.instruction_signal.emit(
            "Error: The mount flipped pier side during the sweep. Start where the RA sweep "
            "won't cross a meridian limit.", True)
        return False

    def _run_phase_1(self) -> bool:
        self.phase = 1
        self.measurements = []

        sweep_deg = float(self.config.get("sweep_deg", DEFAULT_SWEEP_DEG))
        if not MIN_SWEEP_DEG <= sweep_deg <= MAX_SWEEP_DEG:
            self.instruction_signal.emit(
                f"Error: Sweep must be {MIN_SWEEP_DEG:.0f}-{MAX_SWEEP_DEG:.0f}°, got {sweep_deg:.1f}°.", True)
            return False

        # Prove the whole chain works, and learn the mount's Dec for scaling the
        # Jogs, before anything moves. Nothing below this point runs if capture,
        # solve, the FITS header, or the mount readout fail.
        self.instruction_signal.emit("Checking camera and plate solve before moving...", False)
        start = self._capture_and_solve()
        if not start:
            logger.error("Pre-flight capture/solve failed. Mount was not moved.")
            self.instruction_signal.emit("Error: Pre-flight solve failed. Mount not moved. See log.", True)
            return False
        mount = self.tsx.get_mount_state()
        if mount is None:
            logger.error("Could not read the mount's position from TSX. Mount was not moved.")
            self.instruction_signal.emit("Error: Could not read the mount's position. Mount not moved.", True)
            return False
        logger.info(f"Pre-flight: {self._describe(start)}; {mount.describe()}")
        logger.info(f"Site: lat {self.site.latitude_deg:.4f}°, lon {self.site.longitude_deg:.4f}°, "
                    f"elevation {self.site.elevation_m:.0f} m")
        if mount.tracking is False:
            logger.warning("TSX reports the mount is not tracking.")
        if abs(mount.dec_deg) > MAX_JOG_ABS_DEC_DEG:
            message = (f"The mount reports Dec {mount.dec_deg:.1f}° (home position or close to it), so the scope "
                       f"points along the RA axis and an RA sweep barely moves the stars. Move the Dec axis "
                       f"until the mount reports below {MAX_JOG_ABS_DEC_DEG:.0f}°. Mount not moved.")
            logger.error(message)
            self.instruction_signal.emit(f"Error: {message}", True)
            return False
        self.jog_dec = mount.dec_deg
        self.start_beyond_pole = start.exposure.beyond_pole if start.exposure else None

        # Bound the 3-point sweep around the current start position.
        half_sweep = sweep_deg / 2.0
        logger.info(f"Rotating RA axis {-half_sweep} degrees to start bounded sweep...")
        self.instruction_signal.emit("Slewing to start position...", False)
        if not self._rotate_ra_axis(-half_sweep):
            logger.error("Initial slew failed. Aborting Phase 1.")
            self.instruction_signal.emit(f"Error: {self.last_jog_error or 'Mount slew failed.'}", True)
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

            logger.info(f"Point {i+1} saved: {self._describe(measurement)}")
            if not self._check_pier_side(measurement):
                return False
            self.measurements.append(measurement)

            if i < 2:
                offset_deg = slew_offsets[i]
                logger.info(f"Rotating RA axis {offset_deg} degrees for next point...")
                self.instruction_signal.emit("Slewing mount...", False)
                if not self._rotate_ra_axis(offset_deg):
                    logger.error("Slew failed. Aborting Phase 1.")
                    self.instruction_signal.emit(f"Error: {self.last_jog_error or 'Mount slew failed.'}", True)
                    return False
                time.sleep(2)

        return True

    def _describe(self, measurement: Measurement) -> str:
        observation = measurement.observation
        text = (f"RA {observation.ra_j2000_deg:.6f}°, Dec {observation.dec_j2000_deg:.6f}° (J2000), "
                f"UTC {observation.utc_mid.isoformat()}")
        if measurement.exposure is not None:
            text += f", {measurement.exposure.describe_mount()}"
        return text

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
        steps = self.math_engine.step_angles_deg(vectors, self.mount_axis)
        distance = min(self.math_engine.axis_distance_deg(v, self.mount_axis) for v in vectors)
        logger.info(f"Measured RA axis sweep: {swept:.2f} degrees (commanded {commanded:.2f}); steps "
                    f"{steps[0]:.2f} and {steps[1]:.2f} (commanded {commanded:.2f} and {commanded / 2:.2f}); "
                    f"scope {distance:.2f}° from the fitted axis.")

        # Every step must have happened. One missing step leaves two points on
        # top of each other and the fitted axis can be tens of arcminutes off.
        for got, wanted in zip(steps, (commanded, commanded / 2.0)):
            if got < wanted * MIN_SWEEP_FRACTION:
                logger.error(f"Mount swept only {got:.2f} of {wanted:.2f} degrees. The fit is not usable.")
                self.instruction_signal.emit(f"Error: Mount swept only {got:.1f}° of {wanted:.1f}°.", True)
                return False
        if distance < MIN_AXIS_DISTANCE_DEG:
            logger.error(f"Scope is only {distance:.2f}° from the fitted axis. The fit is not usable.")
            self.instruction_signal.emit(
                f"Error: The scope points only {distance:.1f}° from the RA axis. Move the Dec axis at least "
                f"{MIN_AXIS_DISTANCE_DEG:.0f}° (more is better) away from home and start again.", True)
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
                if self.last_frame_shaky:
                    logger.info("Phase 3 update skipped: stars trailed.")
                else:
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
        logger.info(f"Knob rotation since fit: alt {alt_rad * ARCMIN_PER_RADIAN:+.2f}', "
                    f"az {az_rad * ARCMIN_PER_RADIAN:+.2f}' over {elapsed:.0f} s")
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
