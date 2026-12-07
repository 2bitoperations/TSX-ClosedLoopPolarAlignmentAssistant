from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QLabel, QLineEdit,
                             QPushButton, QVBoxLayout)

from astap_client import find_astap, database_names


class AstapDialog(QDialog):
    """Points the app at ASTAP and its star database when they aren't installed in the standard places."""

    def __init__(self, config_manager, parent=None):
        super().__init__(parent)
        self.config = config_manager
        self.setWindowTitle("ASTAP Plate Solver Location")
        self.resize(640, 220)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "ASTAP solves on this computer and can always be stopped, unlike TSX's Image Link.\n"
            "Leave a field empty to search the standard install locations (see README)."))

        grid = QGridLayout()
        self.exe_edit = QLineEdit(self.config.get("astap_path") or "")
        self.exe_edit.setPlaceholderText("auto: astap_cli / astap on PATH, /Applications/ASTAP.app, /opt/astap")
        exe_btn = QPushButton("Browse…")
        exe_btn.clicked.connect(self._browse_executable)
        grid.addWidget(QLabel("ASTAP program:"), 0, 0)
        grid.addWidget(self.exe_edit, 0, 1)
        grid.addWidget(exe_btn, 0, 2)

        self.db_edit = QLineEdit(self.config.get("astap_db_dir") or "")
        self.db_edit.setPlaceholderText("auto: /srv/astap-databases/d50, /usr/local/opt/astap, /opt/astap, /usr/share/astap/data")
        db_btn = QPushButton("Browse…")
        db_btn.clicked.connect(self._browse_database)
        grid.addWidget(QLabel("Star database folder:"), 1, 0)
        grid.addWidget(self.db_edit, 1, 1)
        grid.addWidget(db_btn, 1, 2)
        layout.addLayout(grid)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.exe_edit.textChanged.connect(self._refresh)
        self.db_edit.textChanged.connect(self._refresh)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _browse_executable(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select the astap or astap_cli program")
        if path:
            # Picking the macOS app bundle means its inner executable.
            if path.endswith(".app"):
                path += "/Contents/MacOS/astap"
            self.exe_edit.setText(path)

    def _browse_database(self):
        path = QFileDialog.getExistingDirectory(self, "Select the folder holding the d50_*.1476 (or d20/d80) files")
        if path:
            self.db_edit.setText(path)

    def _refresh(self):
        db_dir = self.db_edit.text().strip()
        setup = find_astap(self.exe_edit.text().strip() or None, db_dir or None)
        text = setup.describe()
        if db_dir and not database_names(db_dir):
            text += f"\nNo star database files (*.1476 or *.290) in {db_dir}."
        if not setup.usable:
            text += "\nUntil both are found, plate solving uses TSX Image Link."
        self.status.setText(text)

    def _save(self):
        for key, edit in (("astap_path", self.exe_edit), ("astap_db_dir", self.db_edit)):
            value = edit.text().strip()
            if value:
                self.config.set(key, value)
            else:
                self.config.delete(key)
        self.accept()
