from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                               QSplitter, QPlainTextEdit, QLabel, QPushButton, QFrame)
from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont, QTextCursor
import pyqtgraph as pg
import logging
from alignment_controller import AlignmentController
from math_engine import MathEngine
from calibration_wizard import CalibrationWizard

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
        self.math_engine = MathEngine()
        
        self.init_ui()
        self.setup_logging()
        
    def init_ui(self):
        # Main widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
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
        control_layout.addStretch()
        control_layout.addWidget(self.wizard_btn)
        control_layout.addWidget(self.reset_btn)
        
        main_layout.addLayout(control_layout)
        
        # Splitter for Log (Left) and Content (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter, 1)
        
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
        # Assuming we want a scatter plot or a line showing convergence
        self.error_plot = self.plot_widget.plot(pen=None, symbol='o', symbolSize=8, symbolBrush='b')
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
        right_layout.addWidget(instruction_frame, 1)
        
        splitter.addWidget(right_pane)
        
        # Set initial splitter sizes (30% log, 70% content)
        splitter.setSizes([360, 840])

    def setup_logging(self):
        # Route standard logger to the UI text edit
        self.log_handler = QTextEditLogger(self)
        # Import the formatter from our logger module to keep the exact timestamp format
        from logger import MillisecondFormatter
        self.log_handler.setFormatter(MillisecondFormatter())
        self.log_handler.appendPlainText.connect(self.append_log)
        logging.getLogger().addHandler(self.log_handler)
        
    def append_log(self, msg):
        self.log_widget.appendPlainText(msg)
        # Scroll to bottom
        cursor = self.log_widget.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_widget.setTextCursor(cursor)

    def update_instruction(self, text: str, is_error: bool = False):
        self.instruction_label.setText(text)
        if is_error:
            self.instruction_label.setStyleSheet("color: #F44336;") # Red text
        else:
            self.instruction_label.setStyleSheet("color: #4CAF50;") # Green text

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
            
        self.error_plot.setData(self.graph_x_data, self.graph_y_data)

    def start_alignment(self):
        if self.controller and self.controller.isRunning():
            return
            
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.wizard_btn.setEnabled(False)
        
        # Clear graph
        self.graph_x_data = []
        self.graph_y_data = []
        self.error_plot.setData([], [])
        
        self.controller = AlignmentController(self.tsx_client, self.config_manager, self.math_engine)
        self.controller.instruction_signal.connect(self.update_instruction)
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
        self.update_instruction("Alignment stopped.")

    def run_wizard(self):
        wizard = CalibrationWizard(self.tsx_client, self.config_manager, self)
        wizard.exec()

    def reset_calibration(self):
        self.config_manager.reset_mount_calibration()
        logging.getLogger(__name__).info("Mount calibration reset successfully.")
