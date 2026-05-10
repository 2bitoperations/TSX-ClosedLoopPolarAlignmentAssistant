from PyQt6.QtCore import QThread, pyqtSignal
from tsx_client import TSXClient
from focus_engine import FocusEngine
import numpy as np
import logging
import time

logger = logging.getLogger(__name__)

class FocusController(QThread):
    log_signal = pyqtSignal(str)
    image_update_signal = pyqtSignal(np.ndarray, list)
    metrics_update_signal = pyqtSignal(float, list)
    finished_signal = pyqtSignal()
    
    def __init__(self, tsx_client: TSXClient, focus_engine: FocusEngine, mode: str):
        super().__init__()
        self.tsx = tsx_client
        self.engine = focus_engine
        self.mode = mode
        self.running = False
        
    def run(self):
        self.running = True
        self.log_signal.emit(f"Starting {self.mode} Focus Loop...")
        
        # 1. Clear any existing subframe and take a full frame to find the star
        self.log_signal.emit("Clearing subframes for initial full-frame capture...")
        self.tsx.clear_subframe()
        
        path = self.tsx.capture_image()
        if not path or not self.running:
            self.log_signal.emit("Initial capture failed. Aborting.")
            self.running = False
            self.finished_signal.emit()
            return
            
        local_path = self.tsx.fetch_file(path)
        img_data = self.engine.load_fits(local_path)
        if img_data is None:
            self.log_signal.emit("Failed to load initial FITS file. Aborting.")
            self.running = False
            self.finished_signal.emit()
            return
            
        # 2. Auto-subframe
        self.log_signal.emit("Finding brightest star for auto-subframing...")
        sx, sy, sw, sh = self.engine.auto_subframe_coords(img_data, box_size=400)
        self.log_signal.emit(f"Subframing around ({sx}, {sy}) size {sw}x{sh}")
        
        if not self.tsx.set_subframe(sx, sy, sw, sh):
            self.log_signal.emit("Failed to set TSX subframe. Continuing with full frame (slow).")
            
        # 3. Continuous Loop
        while self.running:
            start_time = time.time()
            
            # Capture
            path = self.tsx.capture_image()
            if not path:
                self.log_signal.emit("Capture failed. Retrying...")
                time.sleep(0.5)
                continue
                
            local_path = self.tsx.fetch_file(path)
            img_data = self.engine.load_fits(local_path)
            if img_data is None:
                continue
                
            # Analysis
            overlays = []
            total_err = 0.0
            spike_errs = []
            
            if self.mode == "FWHM":
                fwhm, overlays = self.engine.calculate_fwhm(img_data)
                total_err = fwhm
            elif self.mode == "Bahtinov":
                err, overlays = self.engine.calculate_bahtinov(img_data)
                total_err = err
            elif self.mode == "Tri-Bahtinov":
                err, s_errs, overlays = self.engine.calculate_tri_bahtinov(img_data)
                total_err = err
                spike_errs = s_errs
                
            # Emit signals to UI
            self.image_update_signal.emit(img_data, overlays if overlays else [])
            self.metrics_update_signal.emit(total_err, spike_errs)
            
            # Throttle loop slightly if it's too fast
            elapsed = time.time() - start_time
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)
                
        # Clean up
        self.log_signal.emit("Focus loop stopped. Clearing subframes.")
        self.tsx.clear_subframe()
        self.finished_signal.emit()

    def stop(self):
        self.running = False
