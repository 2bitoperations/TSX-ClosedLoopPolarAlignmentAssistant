from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QMessageBox, QProgressDialog
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from tsx_client import TSXClient
from math_engine import MathEngine, Observation, Site
import logging

logger = logging.getLogger(__name__)

class CalibrationWorker(QThread):
    finished_signal = pyqtSignal(object, object) # Observation, Site
    error_signal = pyqtSignal(str)
    
    def __init__(self, tsx_client: TSXClient, scale_hint=None):
        super().__init__()
        self.tsx = tsx_client
        self.scale_hint = scale_hint
        
    def run(self):
        # The measurement assumes the mount tracks between the two frames.
        if not self.tsx.set_tracking(True):
            self.error_signal.emit("Could not enable tracking.")
            return
            
        # Just do a capture and solve honoring TSX settings
        path = self.tsx.capture_image()
        if not path:
            self.error_signal.emit("Image capture failed.")
            return
            
        res = self.tsx.plate_solve(path, scale_hint=self.scale_hint)
        if not res:
            self.error_signal.emit("Plate solve failed.")
            return
            
        exposure = self.tsx.get_exposure_info(path)
        if exposure is None:
            self.error_signal.emit("Could not read the frame's FITS header.")
            return
            
        observation = Observation(res['ra'] * 15.0, res['dec'], exposure.utc_mid)
        self.finished_signal.emit(observation, Site(exposure.latitude_deg, exposure.longitude_deg, exposure.elevation_m))

class CalibrationWizard(QDialog):
    def __init__(self, tsx_client: TSXClient, config_manager, parent=None):
        super().__init__(parent)
        self.tsx = tsx_client
        self.config = config_manager
        self.math_engine = MathEngine()
        
        self.setWindowTitle("Mount Screw Calibration Wizard")
        self.resize(500, 400)
        self.setModal(True)
        
        self.state = 'INIT'
        self.axis_calibrating = 'AZIMUTH'
        self.point1 = None
        self.point2 = None
        
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        self.instruction_label = QLabel("Welcome to the Mount Screw Calibration Wizard.\n\n"
                                        "This wizard calculates how far your mount moves per screw turn. "
                                        "We will calibrate Azimuth first.")
        self.instruction_label.setWordWrap(True)
        self.instruction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.instruction_label, 1)
        
        btn_layout = QHBoxLayout()
        self.action_btn = QPushButton("Start Azimuth Calibration")
        self.action_btn.clicked.connect(self.on_action)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        
        btn_layout.addWidget(self.cancel_btn)
        btn_layout.addWidget(self.action_btn)
        layout.addLayout(btn_layout)
        
    def on_action(self):
        if self.state == 'INIT':
            self.capture_point_1()
        elif self.state == 'WAITING_FOR_TURN':
            self.capture_point_2()
        elif self.state == 'AZ_DONE':
            self.axis_calibrating = 'ALTITUDE'
            self.state = 'INIT'
            self.capture_point_1()
        elif self.state == 'ALL_DONE':
            self.accept()
            
    def capture_point_1(self):
        self.instruction_label.setText(f"Capturing initial image for {self.axis_calibrating}...")
        self.action_btn.setEnabled(False)
        
        self.worker = CalibrationWorker(self.tsx, self.config.get("image_scale", None))
        self.worker.finished_signal.connect(self.on_point1_done)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()
        
    def on_point1_done(self, observation, site):
        self.point1 = observation
        self.state = 'WAITING_FOR_TURN'
        self.instruction_label.setText(f"Initial {self.axis_calibrating} image solved.\n\n"
                                       f"Please turn your {self.axis_calibrating.lower()} adjustment screw EXACTLY 2 FULL TURNS.\n\n"
                                       "Click 'Continue' when done.")
        self.action_btn.setText("Continue")
        self.action_btn.setEnabled(True)
        
    def capture_point_2(self):
        self.instruction_label.setText(f"Capturing second image for {self.axis_calibrating}...")
        self.action_btn.setEnabled(False)
        
        self.worker = CalibrationWorker(self.tsx, self.config.get("image_scale", None))
        self.worker.finished_signal.connect(self.on_point2_done)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()
        
    def on_point2_done(self, observation, site):
        self.point2 = observation
        
        alt_arcmin, az_arcmin = self.math_engine.measure_knob_turn(self.point1, self.point2, site)
        measured_arcmin = az_arcmin if self.axis_calibrating == 'AZIMUTH' else alt_arcmin
        
        # 2 turns were made
        arcmin_per_turn = abs(measured_arcmin) / 2.0
        
        if self.axis_calibrating == 'AZIMUTH':
            self.config.set("azimuth_arcmin_per_turn", arcmin_per_turn)
            logger.info(f"Azimuth calibration saved: {arcmin_per_turn:.2f} arcmin/turn")
            
            self.state = 'AZ_DONE'
            self.instruction_label.setText(f"Azimuth calibrated at {arcmin_per_turn:.2f} arcmin/turn.\n\n"
                                           "Click below to start Altitude calibration.")
            self.action_btn.setText("Start Altitude Calibration")
            self.action_btn.setEnabled(True)
            
        else:
            self.config.set("altitude_arcmin_per_turn", arcmin_per_turn)
            logger.info(f"Altitude calibration saved: {arcmin_per_turn:.2f} arcmin/turn")
            
            self.state = 'ALL_DONE'
            self.instruction_label.setText("Calibration Complete!\n\n"
                                           "Both axes are calibrated. You can now use the alignment assistant.")
            self.action_btn.setText("Finish")
            self.action_btn.setEnabled(True)
            
    def on_error(self, msg):
        QMessageBox.critical(self, "Error", msg)
        self.instruction_label.setText("An error occurred. See log for details.")
        self.action_btn.setText("Retry")
        self.action_btn.setEnabled(True)
