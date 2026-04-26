from PyQt6.QtCore import QThread, pyqtSignal
from tsx_client import TSXClient
from math_engine import MathEngine
import logging
import time

logger = logging.getLogger(__name__)

class AlignmentController(QThread):
    # Signals for UI updates
    log_signal = pyqtSignal(str)
    instruction_signal = pyqtSignal(str, bool) # text, is_error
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
                
            solve_result = self.tsx.plate_solve(fits_path)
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
        
        for i in range(3):
            if not self.running: return False
            
            logger.info(f"Phase 1: Taking point {i+1} of 3...")
            self.instruction_signal.emit(f"Capturing and solving point {i+1}/3...", False)
            
            res = self._capture_and_solve()
            if not res:
                logger.error(f"Failed to capture/solve point {i+1}. Aborting Phase 1.")
                self.instruction_signal.emit("Error: Plate solve failed. See log.", True)
                return False
                
            self.points.append((res['ra'], res['dec']))
            logger.info(f"Point {i+1} saved: RA {res['ra']:.4f}, Dec {res['dec']:.4f}")
            
            if i < 2:
                logger.info("Slewing ~15 degrees in RA for next point...")
                self.instruction_signal.emit("Slewing mount...", False)
                # Slew 15 degrees (1 hour)
                success = self.tsx.slew_ra(ra_offset_hours=1.0)
                if not success:
                    logger.error("Slew failed. Aborting Phase 1.")
                    self.instruction_signal.emit("Error: Mount slew failed.", True)
                    return False
                # Brief pause after slew
                time.sleep(2)
                
        return True

    def _run_phase_2(self) -> bool:
        self.phase = 2
        try:
            # Determine hemisphere based on average Dec
            avg_dec = sum([p[1] for p in self.points]) / 3.0
            hemi = 'N' if avg_dec > 0 else 'S'
            
            self.mech_x, self.mech_y, err_x, err_y = self.math_engine.calculate_polar_error(self.points, hemisphere=hemi)
            self.pole_ra = self.points[0][0] # Used as projection center
            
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
            res = self._capture_and_solve(attempt_limit=1)
            if not res:
                logger.warning("Phase 3 update missed due to capture/solve failure.")
                time.sleep(1)
                continue
                
            err_x, err_y = self.math_engine.calculate_single_offset(
                res['ra'], res['dec'], self.mech_x, self.mech_y, 
                hemisphere='N' if res['dec'] > 0 else 'S', pole_ra=self.pole_ra
            )
            
            self.graph_update_signal.emit(err_x, err_y)
            
            # Format instructions
            inst = self._format_instructions(err_x, err_y, az_turn_rate, alt_turn_rate)
            self.instruction_signal.emit(inst, False)
            
            # Pause briefly before next cycle
            time.sleep(1)

    def _format_instructions(self, err_x: float, err_y: float, az_rate: float, alt_rate: float) -> str:
        # Simplistic mapping: X -> Azimuth, Y -> Altitude
        # A positive err_x might mean we need to move Right/Clockwise
        # A positive err_y might mean we need to move Up/Raise
        # (This convention needs real-world testing to flip signs if necessary)
        
        az_dir = "Clockwise" if err_x > 0 else "Counterclockwise"
        alt_dir = "Raise" if err_y > 0 else "Lower"
        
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
