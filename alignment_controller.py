from PyQt6.QtCore import QThread, pyqtSignal
from tsx_client import TSXClient
from math_engine import MathEngine
import logging
import time
import math

logger = logging.getLogger(__name__)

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
        self.points = [] # Store RA/Dec tuples
        self.mech_x = 0.0
        self.mech_y = 0.0
        self.pole_ra = 0.0

    def run(self):
        self.running = True
        logger.info("Ensuring full frame capture for Polar Alignment...")
        self.tsx.clear_subframe()
        
        logger.info("Ensuring mount is tracking at sidereal rate...")
        self.tsx.set_tracking(True)
        
        logger.info("Starting Rotational Calibration (Phase 1)...")
        self.instruction_signal.emit("Phase 1: Rotational Calibration...", False)
        
        if not self._run_phase_1():
            self.running = False
            self.finished_signal.emit()
            return

        if not self.running:
            return

        logger.info("Starting Math Engine (Phase 2)...")
        self.instruction_signal.emit("Calculating Mechanical Axis...", False)
        if not self._run_phase_2():
            self.running = False
            self.finished_signal.emit()
            return
            
        if not self.running:
            return

        logger.info("Starting Closed-Loop Refresh (Phase 3)...")
        self._run_phase_3()
        
        self.running = False
        self.finished_signal.emit()

    def stop(self):
        self.running = False
        logger.info("Stopping alignment sequence...")

    def _capture_and_solve(self, attempt_limit=3):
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
                return solve_result
                
            logger.warning(f"Plate solve failed (Attempt {attempt+1}/{attempt_limit})")
            # Fault tolerance: Rotate slightly and retry if in phase 1
            if self.phase == 1 and attempt < attempt_limit - 1:
                logger.info("Slewing 2 degrees RA to clear potential obstruction before retry...")
                self.tsx.slew_ra(ra_offset_hours=2.0 / 15.0) # 2 degrees in hours
            time.sleep(1)
            
        return None

    def _run_phase_1(self) -> bool:
        self.phase = 1
        self.points = []
        
        # Bound the 3-point sweep around the current "no tilt" start position.
        logger.info("Slewing -15 degrees in RA to start bounded sweep...")
        self.instruction_signal.emit("Slewing to start position...", False)
        if not self.tsx.slew_ra(ra_offset_hours=-1.0):
            logger.error("Initial slew failed. Aborting Phase 1.")
            self.instruction_signal.emit("Error: Mount slew failed.", True)
            return False
        time.sleep(2)
        
        slew_offsets = [2.0, -1.0] # +30 degrees for P2, -15 degrees to return to start for P3
        
        for i in range(3):
            if not self.running: return False
            
            logger.info(f"Phase 1: Taking point {i+1} of 3...")
            self.instruction_signal.emit(f"Capturing and solving point {i+1}/3...", False)
            
            res = self._capture_and_solve()
            if not res:
                logger.error(f"Failed to capture/solve point {i+1}. Aborting Phase 1.")
                self.instruction_signal.emit("Error: Plate solve failed. See log.", True)
                return False
                
            self.points.append((res['ra'] * 15.0, res['dec']))
            logger.info(f"Point {i+1} saved: RA {res['ra']:.4f}h, Dec {res['dec']:.4f}°")
            
            if i < 2:
                offset_h = slew_offsets[i]
                logger.info(f"Slewing {offset_h * 15.0} degrees in RA for next point...")
                self.instruction_signal.emit("Slewing mount...", False)
                success = self.tsx.slew_ra(ra_offset_hours=offset_h)
                if not success:
                    logger.error("Slew failed. Aborting Phase 1.")
                    self.instruction_signal.emit("Error: Mount slew failed.", True)
                    return False
                time.sleep(2)
                
        return True

    def _run_phase_2(self) -> bool:
        self.phase = 2
        try:
            # Determine hemisphere based on average Dec
            avg_dec = sum([p[1] for p in self.points]) / 3.0
            hemi = 'N' if avg_dec > 0 else 'S'
            
            self.mech_x, self.mech_y, err_x, err_y = self.math_engine.calculate_polar_error(self.points, hemisphere=hemi)
            # Use the final point (which is the parking position) as the projection center
            # This ensures the projection Y-axis aligns with the local meridian (Altitude axis)
            self.pole_ra = self.points[-1][0] 
            
            # Since the mount tracks at sidereal rate, the vector from the mechanical pole
            # to the telescope pointing is constant in the sky frame. We calculate this target
            # vector using the last captured point, which parked the scope for Phase 3.
            last_ra, last_dec = self.points[-1]
            pole_dec = 90.0 if hemi == 'N' else -90.0
            t_x, t_y = self.math_engine.stereographic_projection(last_ra, last_dec, self.pole_ra, pole_dec)
            
            self.target_x = t_x - self.mech_x
            self.target_y = t_y - self.mech_y
            
            self.phase_2_time = time.time()
            
            logger.info(f"Mechanical Axis calculated: x={self.mech_x:.2f}, y={self.mech_y:.2f} (arcmin from pole)")
            return True
        except Exception as e:
            logger.error(f"Math Engine Error: {e}")
            self.instruction_signal.emit("Error: Could not calculate axis.", True)
            return False

    def _run_phase_3(self):
        self.phase = 3
        
        az_turn_rate = self.config.get("azimuth_arcmin_per_turn")
        alt_turn_rate = self.config.get("altitude_arcmin_per_turn")
        
        while self.running:
            self.status_signal.emit("Capturing & Solving...", False)
            res = self._capture_and_solve(attempt_limit=1)
            if not res:
                logger.warning("Phase 3 update missed due to capture/solve failure.")
                self.status_signal.emit("Solve failed (shake/clouds). Retrying...", True)
                time.sleep(2)
                continue
                
            self.status_signal.emit("Idle", False)
                
            err_x, err_y = self.math_engine.calculate_single_offset(
                res['ra'] * 15.0, res['dec'], self.target_x, self.target_y, 
                hemisphere='N' if res['dec'] > 0 else 'S', pole_ra=self.pole_ra
            )
            
            # Derotate the Sky Frame error back to the Earth Frame to stabilize Alt/Az
            dt_hours = (time.time() - getattr(self, 'phase_2_time', time.time())) / 3600.0
            angle_rad = math.radians(15.0 * dt_hours)
            
            err_earth_x = err_x * math.cos(angle_rad) + err_y * math.sin(angle_rad)
            err_earth_y = -err_x * math.sin(angle_rad) + err_y * math.cos(angle_rad)
            
            self.graph_update_signal.emit(err_earth_x, err_earth_y)
            
            # Format instructions using stabilized Earth-frame vectors
            inst = self._format_instructions(err_earth_x, err_earth_y, az_turn_rate, alt_turn_rate)
            self.instruction_signal.emit(inst, False)
            
            # Pause briefly before next cycle
            time.sleep(1)

    def _format_instructions(self, err_x: float, err_y: float, az_rate: float, alt_rate: float) -> str:
        # Stereographic Projection Derivation:
        # +X points West (Left). So err_x > 0 means move Left (West).
        # +Y points towards the North Horizon (away from Zenith).
        # Raising the mount moves it towards Zenith (-Y). So err_y > 0 (needs +Y) means Lower.
        
        az_dir = "Left (West)" if err_x > 0 else "Right (East)"
        alt_dir = "Lower" if err_y > 0 else "Raise"
        
        az_val = abs(err_x)
        alt_val = abs(err_y)
        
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
