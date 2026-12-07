import logging
from datetime import datetime
from typing import Dict, List

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                             QHeaderView, QLabel, QPlainTextEdit, QPushButton, QSpinBox, QSplitter,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from backfocus_controller import BackfocusController
from backfocus_engine import (CENTER, CORNERS, TILE_NAMES, BackfocusEngine, BackfocusResult, FrameMeasurement,
                              OpticsSettings, critical_focus_zone_microns)

TILE_COLORS = ["#e53935", "#888888", "#43a047", "#888888", "#ffffff", "#888888", "#fb8c00", "#888888", "#1e88e5"]
SHOWN_TILES = (CENTER,) + CORNERS
SPACING_NOT_SET = -100.0  # The spin box's minimum, shown as "not set"

logger = logging.getLogger(__name__)


class BackfocusWindow(QWidget):
    """Backfocus (corrector spacing) and tilt from a focus sweep, plus a spacing history across runs."""

    def __init__(self, tsx_client, config_manager, parent=None):
        super().__init__(parent)
        self.tsx = tsx_client
        self.config = config_manager
        self.engine = BackfocusEngine()
        self.controller = None
        self.frames: List[FrameMeasurement] = []
        self._build()
        self._refresh_history()

    # --- Layout ---
    def _build(self):
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        settings = QGroupBox("Sweep and optics")
        form = QFormLayout(settings)

        self.step_spin = self._int_spin(1, 100000, self.config.get("backfocus_step", 18))
        self.step_spin.setToolTip("Focuser steps between frames. The ends of the sweep should be clearly out of "
                                  "focus (stars ~3x their focused size) in every corner.")
        form.addRow("Step (focuser steps):", self.step_spin)
        self.points_spin = self._int_spin(5, 41, self.config.get("backfocus_points", 15))
        form.addRow("Points:", self.points_spin)

        self.focal_ratio_spin = self._double_spin(1.0, 40.0, 2, self.config.get("focal_ratio", 6.3))
        self.focal_ratio_spin.setToolTip("Working focal ratio with the corrector. 2026-11-28 plate solves: "
                                         "1470 mm / 235 mm = f/6.3.")
        form.addRow("Focal ratio:", self.focal_ratio_spin)
        self.obstruction_spin = self._double_spin(0.0, 0.6, 2, self.config.get("central_obstruction", 0.36))
        self.obstruction_spin.setToolTip("Secondary obstruction diameter / aperture (C9.25: about 0.36).")
        form.addRow("Central obstruction:", self.obstruction_spin)
        self.mps_spin = self._double_spin(0.0, 1000.0, 3, self.config.get("microns_per_step", 0.0))
        self.mps_spin.setToolTip("Image-plane microns per focuser step. 0 = measure it from the V-curve slope "
                                 "(needed for a primary-mirror focuser, where it isn't a fixed spec).")
        form.addRow("µm per step (0 = auto):", self.mps_spin)
        self.outward_check = QCheckBox("Higher focuser position moves focus outward")
        self.outward_check.setChecked(bool(self.config.get("focuser_increases_outward", True)))
        self.outward_check.setToolTip("Only sets the TOWARDS/AWAY wording for a single run. The spacing fit "
                                      "below doesn't depend on it.")
        form.addRow(self.outward_check)
        stored = self.config.get("current_spacing_mm")
        self.spacing_spin = self._double_spin(SPACING_NOT_SET, 500.0, 2,
                                              SPACING_NOT_SET if stored is None else stored)
        self.spacing_spin.setSpecialValueText("not set")
        self.spacing_spin.setToolTip("The corrector-to-sensor spacing for this run. Only differences between runs "
                                     "matter, so a relative value works (0 = today's base, 10 = a 10 mm spacer "
                                     "added). Set to the bottom of the range ('not set') to skip the history. Runs at two "
                                     "or more spacings give the spacing with zero backfocus error. 0 = don't record.")
        form.addRow("Current spacing (mm):", self.spacing_spin)
        left_layout.addWidget(settings)

        buttons = QHBoxLayout()
        self.start_btn = QPushButton("Start Sweep")
        self.start_btn.clicked.connect(self.start_sweep)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.folder_btn = QPushButton("Analyze Folder…")
        self.folder_btn.setToolTip("Re-analyze FITS frames from an earlier sweep (each needs FOCPOS in its header).")
        self.folder_btn.clicked.connect(self.analyze_folder)
        for button in (self.start_btn, self.stop_btn, self.folder_btn):
            buttons.addWidget(button)
        left_layout.addLayout(buttons)

        self.result_label = QLabel("Focus roughly first (Focusing Tools tab), then sweep.")
        self.result_label.setWordWrap(True)
        self.result_label.setFont(QFont("Arial", 12))
        self.result_label.setStyleSheet("background-color: #2b2b2b; color: #e0e0e0; padding: 8px; border-radius: 6px;")
        left_layout.addWidget(self.result_label)

        history = QGroupBox("Spacing history")
        history_layout = QVBoxLayout(history)
        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["When", "Spacing (mm)", "Error (steps)", "Error (µm)"])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        history_layout.addWidget(self.history_table)
        self.spacing_label = QLabel()
        self.spacing_label.setWordWrap(True)
        self.spacing_label.setStyleSheet("font-weight: bold;")
        history_layout.addWidget(self.spacing_label)
        clear_btn = QPushButton("Clear History")
        clear_btn.clicked.connect(self.clear_history)
        history_layout.addWidget(clear_btn)
        left_layout.addWidget(history, 1)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.plot = pg.PlotWidget(title="HFR by region vs focuser position")
        self.plot.setLabel("left", "HFR", units="px")
        self.plot.setLabel("bottom", "Focuser position")
        self.plot.showGrid(x=True, y=True)
        self.plot.addLegend()
        self.scatter: Dict[int, pg.PlotDataItem] = {}
        self.curves: Dict[int, pg.PlotDataItem] = {}
        for tile in SHOWN_TILES:
            color = TILE_COLORS[tile]
            self.scatter[tile] = self.plot.plot(pen=None, symbol="o", symbolSize=7, symbolBrush=color,
                                                name=TILE_NAMES[tile])
            self.curves[tile] = self.plot.plot(pen=pg.mkPen(color, width=3 if tile == CENTER else 1.5))
        right_layout.addWidget(self.plot, 3)
        self.log_widget = QPlainTextEdit()
        self.log_widget.setReadOnly(True)
        self.log_widget.setFont(QFont("Courier", 10))
        right_layout.addWidget(self.log_widget, 1)
        splitter.addWidget(right)
        splitter.setSizes([420, 800])

    def _int_spin(self, low, high, value):
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(int(value))
        return spin

    def _double_spin(self, low, high, decimals, value):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setValue(float(value))
        return spin

    # --- Settings ---
    def _optics(self) -> OpticsSettings:
        self.config.set("backfocus_step", self.step_spin.value())
        self.config.set("backfocus_points", self.points_spin.value())
        self.config.set("focal_ratio", self.focal_ratio_spin.value())
        self.config.set("central_obstruction", self.obstruction_spin.value())
        self.config.set("microns_per_step", self.mps_spin.value())
        self.config.set("focuser_increases_outward", self.outward_check.isChecked())
        self.config.set("current_spacing_mm", self._spacing())
        return OpticsSettings(focal_ratio=self.focal_ratio_spin.value(),
                              central_obstruction=self.obstruction_spin.value(),
                              microns_per_step=self.mps_spin.value() or None,
                              focuser_increases_outward=self.outward_check.isChecked())

    def _spacing(self):
        value = self.spacing_spin.value()
        return None if value <= SPACING_NOT_SET else value

    # --- Runs ---
    def _start(self, controller: BackfocusController):
        self.frames = []
        for item in list(self.scatter.values()) + list(self.curves.values()):
            item.setData([], [])
        self.log_widget.clear()
        self.controller = controller
        controller.log_signal.connect(self.log_widget.appendPlainText)
        controller.point_signal.connect(self.on_point)
        controller.result_signal.connect(self.on_result)
        controller.finished_signal.connect(self.on_finished)
        self._set_running(True)
        controller.start()

    def start_sweep(self):
        if self.controller and self.controller.isRunning():
            return
        self.result_label.setText("Sweeping…")
        self._start(BackfocusController(self.tsx, self.engine, self._optics(),
                                        step=self.step_spin.value(), points=self.points_spin.value(),
                                        spacing_mm=self._spacing()))

    def analyze_folder(self):
        if self.controller and self.controller.isRunning():
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Select the frames of one focus sweep", "",
                                                "FITS (*.fit *.fits *.fts)")
        if files:
            self.result_label.setText(f"Analyzing {len(files)} frames…")
            self._start(BackfocusController(None, self.engine, self._optics(), files=files,
                                            spacing_mm=self._spacing()))

    def stop(self):
        if self.controller:
            self.controller.stop()

    def _set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.folder_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def on_finished(self):
        self._set_running(False)

    def on_point(self, frame: FrameMeasurement):
        self.frames.append(frame)
        for tile in SHOWN_TILES:
            points = [(f.position, f.tile_hfr[tile]) for f in self.frames if f.tile_hfr[tile] is not None]
            self.scatter[tile].setData([p for p, _ in points], [h for _, h in points])

    def on_result(self, result):
        if result is None:
            self.result_label.setText("No result: the center and at least two corners must each pass through "
                                      "focus. Widen the sweep or lengthen the exposure.")
            return
        positions = [f.position for f in self.frames]
        xs = np.linspace(min(positions), max(positions), 200)
        for tile in SHOWN_TILES:
            fit = result.fits.get(tile)
            self.curves[tile].setData(xs, [fit.hfr_at(x) for x in xs] if fit else [])
        self.result_label.setText(result.summary(self.outward_check.isChecked()))
        self._record(result)

    def _record(self, result: BackfocusResult):
        spacing = self._spacing()
        if spacing is None:
            return
        runs = list(self.config.get("backfocus_runs", []))
        runs.append({"when": datetime.now().isoformat(timespec="seconds"), "spacing_mm": spacing,
                     "delta_steps": result.delta_steps, "delta_microns": result.delta_microns})
        self.config.set("backfocus_runs", runs)
        logger.info(f"Recorded run {len(runs)} in the spacing history: {spacing:.2f} mm, "
                    f"{result.delta_steps:+.1f} steps")
        self._refresh_history()
        fit = self.engine.optimal_spacing(runs)
        if fit is not None:
            logger.info(f"Spacing fit over {fit.runs} runs: best {fit.optimal_spacing_mm:.2f} mm, "
                        f"{fit.error_per_mm:+.1f} {fit.units} per mm; runs "
                        + "; ".join(f"{r['spacing_mm']:.2f} mm {r['delta_steps']:+.1f} steps"
                                    + ("" if r.get("delta_microns") is None else f" / {r['delta_microns']:+.0f} µm")
                                    for r in runs))

    def clear_history(self):
        self.config.set("backfocus_runs", [])
        self._refresh_history()

    def _refresh_history(self):
        runs = self.config.get("backfocus_runs", [])
        self.history_table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            microns = run.get("delta_microns")
            values = [run["when"].replace("T", " "), f"{run['spacing_mm']:.2f}", f"{run['delta_steps']:+.1f}",
                      "?" if microns is None else f"{microns:+.0f}"]
            for col, value in enumerate(values):
                self.history_table.setItem(row, col, QTableWidgetItem(value))
        fit = self.engine.optimal_spacing(runs)
        if fit is None:
            self.spacing_label.setText("Run sweeps at two or more spacings (entered above) to solve for the best "
                                       "spacing.")
        else:
            cfz = critical_focus_zone_microns(self.focal_ratio_spin.value())
            self.spacing_label.setText(
                f"Best spacing: {fit.optimal_spacing_mm:.2f} mm (from {fit.runs} runs; the error changes "
                f"{abs(fit.error_per_mm):.1f} {fit.units} per mm). The critical focus zone is ±{cfz:.0f} µm.")
