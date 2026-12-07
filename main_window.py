from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                               QSplitter, QPlainTextEdit, QLabel, QPushButton, QFrame,
                               QTabWidget, QComboBox, QDoubleSpinBox)
from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont, QTextCursor
import pyqtgraph as pg
import logging
import numpy as np
import cv2
from alignment_controller import AlignmentController, DEFAULT_SWEEP_DEG, MIN_SWEEP_DEG, MAX_SWEEP_DEG
from math_engine import MathEngine
from calibration_wizard import CalibrationWizard
from astap_client import AstapClient, find_astap
from astrometry_client import AstrometryClient, find_astrometry
from astap_dialog import AstapDialog
from backfocus_window import BackfocusWindow
from focus_engine import FocusEngine
from focus_controller import FocusController

class QTextEditLogger(logging.Handler, QObject):
    appendPlainText = pyqtSignal(str)
    
    def __init__(self, parent=None):
        QObject.__init__(self, parent)
        logging.Handler.__init__(self)
        
    def emit(self, record):
        msg = self.format(record)
        self.appendPlainText.emit(msg)

class MainWindow(QMainWindow):
    def __init__(self, tsx_client, config_manager):
        super().__init__()
        self.tsx_client = tsx_client
        self.config_manager = config_manager
        
        self.setWindowTitle("TSX Closed-Loop Polar Alignment Assistant")
        self.resize(1200, 800)
        
        self.controller = None
        self.focus_controller = None
        self.math_engine = MathEngine()
        self.focus_engine = FocusEngine()
        
        self.init_ui()
        self.setup_logging()
        
    def init_ui(self):
        # Main widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)
        
        self.init_pa_tab()
        self.init_focus_tab()
        self.backfocus_tab = BackfocusWindow(self.tsx_client, self.config_manager)
        self.tabs.addTab(self.backfocus_tab, "Backfocus")
        
    def init_pa_tab(self):
        self.pa_tab = QWidget()
        pa_layout = QVBoxLayout(self.pa_tab)
        
        # Toolbar / Controls at the top
        control_layout = QHBoxLayout()
        self.start_btn = QPushButton("Start Alignment")
        self.start_btn.clicked.connect(self.start_alignment)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_alignment)
        self.stop_btn.setEnabled(False)
        self.wizard_btn = QPushButton("Calibration Wizard")
        self.wizard_btn.clicked.connect(self.run_wizard)
        self.reset_btn = QPushButton("Reset Mount Calibration")
        self.reset_btn.clicked.connect(self.reset_calibration)
        
        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        self.scale_label = QLabel("Image Scale (arcsec/px):")
        self.scale_spinbox = QDoubleSpinBox()
        self.scale_spinbox.setDecimals(2)
        self.scale_spinbox.setRange(0.00, 50.0)
        self.scale_spinbox.setSingleStep(0.1)
        self.scale_spinbox.setToolTip("Set to 0.0 to attempt blind solve")
        
        saved_scale = self.config_manager.get("image_scale", None)
        if saved_scale is not None:
            self.scale_spinbox.setValue(float(saved_scale))
        else:
            self.scale_spinbox.setValue(0.0)
            
        self.scale_spinbox.valueChanged.connect(lambda v: self.config_manager.set("image_scale", v if v > 0.0 else None))
        
        self.sweep_label = QLabel("RA Sweep (°):")
        self.sweep_spinbox = QDoubleSpinBox()
        self.sweep_spinbox.setDecimals(0)
        self.sweep_spinbox.setRange(MIN_SWEEP_DEG, MAX_SWEEP_DEG)
        self.sweep_spinbox.setSingleStep(5.0)
        self.sweep_spinbox.setToolTip("Total RA axis rotation across the 3 points. Wider is more accurate.")
        self.sweep_spinbox.setValue(float(self.config_manager.get("sweep_deg", DEFAULT_SWEEP_DEG)))
        self.sweep_spinbox.valueChanged.connect(lambda v: self.config_manager.set("sweep_deg", v))
        
        control_layout.addSpacing(20)
        control_layout.addWidget(self.scale_label)
        control_layout.addWidget(self.scale_spinbox)
        control_layout.addSpacing(20)
        control_layout.addWidget(self.sweep_label)
        control_layout.addWidget(self.sweep_spinbox)
        control_layout.addStretch()
        control_layout.addWidget(self.wizard_btn)
        control_layout.addWidget(self.reset_btn)
        
        pa_layout.addLayout(control_layout)

        # Plate solver: config's plate_solver, or by default ASTAP, then astrometry.net, then TSX Image Link
        solver_layout = QHBoxLayout()
        self.solver_label = QLabel()
        self.astap_btn = QPushButton("Set ASTAP Location…")
        self.astap_btn.setToolTip("Point the app at ASTAP and its star database if they aren't in the standard places")
        self.astap_btn.clicked.connect(self.configure_astap)
        solver_layout.addWidget(self.solver_label, 1)
        solver_layout.addWidget(self.astap_btn)
        pa_layout.addLayout(solver_layout)
        self.refresh_solver_label()
        
        # Splitter for Log (Left) and Content (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        pa_layout.addWidget(splitter, 1)
        
        # Left Pane: Log
        self.log_widget = QPlainTextEdit()
        self.log_widget.setReadOnly(True)
        self.log_widget.setFont(QFont("Courier", 10))
        splitter.addWidget(self.log_widget)
        
        # Right Pane: Graph and Instructions
        right_pane = QWidget()
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        # Top-Right: pyqtgraph Plot
        self.plot_widget = pg.PlotWidget(title="Mount Pointing Error (Rolling 5-10 Min)")
        self.plot_widget.setLabel('left', 'Altitude Error', units='arcmin')
        self.plot_widget.setLabel('bottom', 'Azimuth Error', units='arcmin')
        self.plot_widget.showGrid(x=True, y=True)
        self.error_plot = self.plot_widget.plot(pen=None, symbol='o', symbolSize=8, symbolBrush='b')
        self.latest_point_plot = self.plot_widget.plot(pen=None, symbol='star', symbolSize=16, symbolBrush='g')
        right_layout.addWidget(self.plot_widget, 3) # 3:1 ratio with instructions
        
        # Bottom-Right: Big Clear Instructions
        instruction_frame = QFrame()
        instruction_frame.setFrameShape(QFrame.Shape.StyledPanel)
        instruction_frame.setStyleSheet("background-color: #2b2b2b; border-radius: 8px;")
        instruction_layout = QVBoxLayout(instruction_frame)
        
        self.instruction_label = QLabel("Waiting to start...")
        self.instruction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instruction_label.setFont(QFont("Arial", 24, QFont.Weight.Bold))
        self.instruction_label.setStyleSheet("color: #4CAF50;") # Green text
        self.instruction_label.setWordWrap(True)
        
        instruction_layout.addWidget(self.instruction_label)

        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setFont(QFont("Arial", 14))
        self.status_label.setStyleSheet("color: #aaaaaa;")
        instruction_layout.addWidget(self.status_label)
        
        right_layout.addWidget(instruction_frame, 1)
        
        splitter.addWidget(right_pane)
        splitter.setSizes([360, 840])
        
        self.tabs.addTab(self.pa_tab, "Polar Alignment")

    def init_focus_tab(self):
        self.focus_tab = QWidget()
        focus_layout = QVBoxLayout(self.focus_tab)
        
        # Toolbar
        control_layout = QHBoxLayout()
        self.focus_start_btn = QPushButton("Start Focus Loop")
        self.focus_start_btn.clicked.connect(self.start_focus)
        self.focus_stop_btn = QPushButton("Stop")
        self.focus_stop_btn.clicked.connect(self.stop_focus)
        self.focus_stop_btn.setEnabled(False)
        
        self.focus_mode_combo = QComboBox()
        self.focus_mode_combo.addItems(["FWHM", "Bahtinov", "Tri-Bahtinov"])
        
        control_layout.addWidget(self.focus_start_btn)
        control_layout.addWidget(self.focus_stop_btn)
        control_layout.addWidget(QLabel("Mode:"))
        control_layout.addWidget(self.focus_mode_combo)
        control_layout.addStretch()
        
        focus_layout.addLayout(control_layout)
        
        # Main Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        focus_layout.addWidget(splitter, 1)
        
        # Left Pane: Image Preview with Overlays
        self.focus_img_view = pg.ImageView()
        self.focus_img_view.ui.histogram.hide()
        self.focus_img_view.ui.roiBtn.hide()
        self.focus_img_view.ui.menuBtn.hide()
        splitter.addWidget(self.focus_img_view)
        
        # Right Pane: Dual Graphs + Log
        right_pane = QSplitter(Qt.Orientation.Vertical)
        
        # Total Error Plot
        self.focus_total_plot = pg.PlotWidget(title="Total Focus Error")
        self.focus_total_plot.showGrid(x=True, y=True)
        self.focus_total_line = self.focus_total_plot.plot(pen='y', name="Total Error")
        right_pane.addWidget(self.focus_total_plot)
        
        # Individual Spike Error Plot
        self.focus_spike_plot = pg.PlotWidget(title="Spike Errors (Tri-Bahtinov)")
        self.focus_spike_plot.showGrid(x=True, y=True)
        self.focus_spike_plot.addLegend()
        self.focus_spike_line1 = self.focus_spike_plot.plot(pen='r', name="Spike 1")
        self.focus_spike_line2 = self.focus_spike_plot.plot(pen='g', name="Spike 2")
        self.focus_spike_line3 = self.focus_spike_plot.plot(pen='b', name="Spike 3")
        right_pane.addWidget(self.focus_spike_plot)
        
        # Focus Log
        self.focus_log_widget = QPlainTextEdit()
        self.focus_log_widget.setReadOnly(True)
        self.focus_log_widget.setFont(QFont("Courier", 10))
        right_pane.addWidget(self.focus_log_widget)
        
        splitter.addWidget(right_pane)
        splitter.setSizes([600, 600])
        
        self.tabs.addTab(self.focus_tab, "Focusing Tools")

    def setup_logging(self):
        # Route standard logger to the UI text edit
        self.log_handler = QTextEditLogger(self)
        # Import the formatter from our logger module to keep the exact timestamp format
        from logger import MillisecondFormatter
        self.log_handler.setFormatter(MillisecondFormatter())
        self.log_handler.appendPlainText.connect(self.append_log)
        logging.getLogger().addHandler(self.log_handler)
        
    def append_log(self, msg):
        # We can append to both logs or determine based on active tab
        # For simplicity, mirror to both
        self.log_widget.appendPlainText(msg)
        self.focus_log_widget.appendPlainText(msg)
        
        # Scroll to bottom
        cursor = self.log_widget.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_widget.setTextCursor(cursor)
        
        cursor_f = self.focus_log_widget.textCursor()
        cursor_f.movePosition(QTextCursor.MoveOperation.End)
        self.focus_log_widget.setTextCursor(cursor_f)

    def update_instruction(self, text: str, is_error: bool = False):
        self.instruction_label.setText(text)
        if is_error:
            self.instruction_label.setStyleSheet("color: #F44336;") # Red text
        else:
            self.instruction_label.setStyleSheet("color: #4CAF50;") # Green text

    def update_status(self, text: str, is_error: bool):
        self.status_label.setText(text)
        if is_error:
            self.status_label.setStyleSheet("color: #F44336;")
        else:
            self.status_label.setStyleSheet("color: #aaaaaa;")

    def update_graph(self, err_x: float, err_y: float):
        # We need to maintain a rolling window of max N points
        # For pyqtgraph, we just append to the arrays and re-set data
        if not hasattr(self, 'graph_x_data'):
            self.graph_x_data = []
            self.graph_y_data = []
            
        self.graph_x_data.append(err_x)
        self.graph_y_data.append(err_y)
        
        # Keep last 100 points (approx 5-10 minutes if refreshing every few seconds)
        max_points = 100
        if len(self.graph_x_data) > max_points:
            self.graph_x_data = self.graph_x_data[-max_points:]
            self.graph_y_data = self.graph_y_data[-max_points:]
            
        if len(self.graph_x_data) > 1:
            self.error_plot.setData(self.graph_x_data[:-1], self.graph_y_data[:-1])
        else:
            self.error_plot.setData([], [])
            
        self.latest_point_plot.setData([self.graph_x_data[-1]], [self.graph_y_data[-1]])

    def start_alignment(self):
        if self.controller and self.controller.isRunning():
            return
            
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.wizard_btn.setEnabled(False)
        self.sweep_spinbox.setEnabled(False)
        self.astap_btn.setEnabled(False)
        
        # Clear graph
        self.graph_x_data = []
        self.graph_y_data = []
        self.error_plot.setData([], [])
        self.latest_point_plot.setData([], [])
        
        solver, description = self.choose_solver()
        logging.getLogger(__name__).info(f"Plate solver: {description}")
        self.controller = AlignmentController(self.tsx_client, self.config_manager, self.math_engine, solver=solver)
        self.controller.instruction_signal.connect(self.update_instruction)
        self.controller.status_signal.connect(self.update_status)
        self.controller.graph_update_signal.connect(self.update_graph)
        self.controller.finished_signal.connect(self.on_alignment_finished)
        self.controller.start()

    def stop_alignment(self):
        if self.controller and self.controller.isRunning():
            self.controller.stop()

    def on_alignment_finished(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.wizard_btn.setEnabled(True)
        self.sweep_spinbox.setEnabled(True)
        self.astap_btn.setEnabled(True)
        self.update_status("Alignment stopped.", False)

    def astap_setup(self):
        return find_astap(self.config_manager.get("astap_path"), self.config_manager.get("astap_db_dir"))

    def astrometry_setup(self):
        return find_astrometry(self.config_manager.get("solve_field_path"),
                               self.config_manager.get("astrometry_index_dir"))

    def choose_solver(self):
        """
        The local solver to use, or None for TSX Image Link, and a description.
        config "plate_solver": "auto" (default: ASTAP, then astrometry.net, then TSX),
        "astap", "astrometry" or "tsx".
        """
        choice = (self.config_manager.get("plate_solver") or "auto").lower()
        astap, astrometry = self.astap_setup(), self.astrometry_setup()
        if choice == "tsx":
            return None, "TSX Image Link (chosen in config.json)"
        order = {"astap": [astap], "astrometry": [astrometry]}.get(choice, [astap, astrometry])
        for setup in order:
            if setup.usable:
                client = AstapClient(setup) if setup is astap else AstrometryClient(setup)
                return client, setup.describe()
        return None, f"TSX Image Link. {'; '.join(setup.describe() for setup in order)}"

    def refresh_solver_label(self):
        solver, description = self.choose_solver()
        if solver is not None or self.config_manager.get("plate_solver") == "tsx":
            self.solver_label.setText(f"Plate solver: {description}")
            self.solver_label.setStyleSheet("color: #2e7d32;")
        else:
            self.solver_label.setText(f"Plate solver: {description}. "
                                      f"TSX can hang on shaky frames. Install ASTAP or set its location →")
            self.solver_label.setStyleSheet("color: #e65100; font-weight: bold;")

    def configure_astap(self):
        if AstapDialog(self.config_manager, self).exec():
            self.refresh_solver_label()

    def run_wizard(self):
        wizard = CalibrationWizard(self.tsx_client, self.config_manager, self)
        wizard.exec()

    def reset_calibration(self):
        self.config_manager.reset_mount_calibration()
        logging.getLogger(__name__).info("Mount calibration reset successfully.")

    # --- FOCUS LOGIC ---
    def start_focus(self):
        if self.focus_controller and self.focus_controller.isRunning():
            return
            
        self.focus_start_btn.setEnabled(False)
        self.focus_stop_btn.setEnabled(True)
        self.focus_mode_combo.setEnabled(False)
        
        # Clear graphs
        self.focus_t_x = []
        self.focus_t_y = []
        self.focus_s1_y = []
        self.focus_s2_y = []
        self.focus_s3_y = []
        
        self.focus_total_line.setData([], [])
        self.focus_spike_line1.setData([], [])
        self.focus_spike_line2.setData([], [])
        self.focus_spike_line3.setData([], [])
        
        mode = self.focus_mode_combo.currentText()
        self.focus_controller = FocusController(self.tsx_client, self.focus_engine, mode)
        self.focus_controller.log_signal.connect(lambda msg: self.focus_log_widget.appendPlainText(f"[FOCUS] {msg}"))
        self.focus_controller.image_update_signal.connect(self.update_focus_image)
        self.focus_controller.metrics_update_signal.connect(self.update_focus_metrics)
        self.focus_controller.finished_signal.connect(self.on_focus_finished)
        
        self.focus_controller.start()

    def stop_focus(self):
        if self.focus_controller and self.focus_controller.isRunning():
            self.focus_controller.stop()

    def on_focus_finished(self):
        self.focus_start_btn.setEnabled(True)
        self.focus_stop_btn.setEnabled(False)
        self.focus_mode_combo.setEnabled(True)
        self.focus_log_widget.appendPlainText("[FOCUS] Loop stopped.")

    def update_focus_image(self, img_data: np.ndarray, overlays: list):
        # Normalize to 8-bit for drawing
        img_min = np.min(img_data)
        img_max = np.max(img_data)
        if img_max > img_min:
            norm = (img_data - img_min) / (img_max - img_min) * 255.0
        else:
            norm = np.zeros_like(img_data)
            
        norm = norm.astype(np.uint8)
        
        # Convert to BGR for color overlays
        rgb_img = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
        
        color_map = {'r': (255, 0, 0), 'g': (0, 255, 0), 'b': (0, 0, 255), 'y': (255, 255, 0)}
        
        for ov in overlays:
            if isinstance(ov, tuple) and len(ov) == 3:
                # Circle (x, y, r)
                cx, cy, r = ov
                cv2.circle(rgb_img, (int(cx), int(cy)), int(max(1, r)), (0, 255, 0), 2)
            elif isinstance(ov, dict) and 'x1' in ov:
                # Line
                c = color_map.get(ov.get('color', 'r'), (255, 0, 0))
                cv2.line(rgb_img, (int(ov['x1']), int(ov['y1'])), (int(ov['x2']), int(ov['y2'])), c, 2)
                
        # pyqtgraph expects (x, y, color) so we transpose the image (h,w,c) -> (w,h,c)
        pg_img = np.transpose(rgb_img, (1, 0, 2))
        self.focus_img_view.setImage(pg_img, autoRange=False, autoLevels=False)

    def update_focus_metrics(self, total_err: float, spike_errs: list):
        # Rolling window logic
        max_pts = 100
        self.focus_t_x.append(len(self.focus_t_x))
        self.focus_t_y.append(total_err)
        
        if spike_errs and len(spike_errs) >= 3:
            self.focus_s1_y.append(spike_errs[0])
            self.focus_s2_y.append(spike_errs[1])
            self.focus_s3_y.append(spike_errs[2])
            
        if len(self.focus_t_x) > max_pts:
            self.focus_t_x = self.focus_t_x[-max_pts:]
            self.focus_t_y = self.focus_t_y[-max_pts:]
            if self.focus_s1_y:
                self.focus_s1_y = self.focus_s1_y[-max_pts:]
                self.focus_s2_y = self.focus_s2_y[-max_pts:]
                self.focus_s3_y = self.focus_s3_y[-max_pts:]
                
        # Set data. X axis can just be an index for the rolling window.
        x_data = np.arange(len(self.focus_t_x))
        self.focus_total_line.setData(x_data, self.focus_t_y)
        
        if self.focus_s1_y:
            self.focus_spike_line1.setData(x_data, self.focus_s1_y)
            self.focus_spike_line2.setData(x_data, self.focus_s2_y)
            self.focus_spike_line3.setData(x_data, self.focus_s3_y)
