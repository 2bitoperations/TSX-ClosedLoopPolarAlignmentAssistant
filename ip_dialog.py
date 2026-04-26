from PyQt6.QtWidgets import QDialog, QVBoxLayout, QLabel, QLineEdit, QPushButton, QMessageBox
from tsx_client import TSXClient
import logging

logger = logging.getLogger(__name__)

class IPDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("TSX Connection Setup")
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        self.label = QLabel("Enter TSX IP Address:")
        layout.addWidget(self.label)
        
        self.ip_input = QLineEdit("localhost")
        layout.addWidget(self.ip_input)
        
        self.connect_btn = QPushButton("Connect & Validate")
        self.connect_btn.clicked.connect(self.validate_and_connect)
        layout.addWidget(self.connect_btn)
        
        self.validated_ip = None

    def validate_and_connect(self):
        ip = self.ip_input.text().strip()
        if not ip:
            QMessageBox.warning(self, "Error", "Please enter an IP address.")
            return
            
        self.connect_btn.setEnabled(False)
        self.connect_btn.setText("Connecting...")
        
        # Test connection
        client = TSXClient(host=ip, timeout=5.0)
        logger.info(f"Attempting to validate connection to TSX at {ip}...")
        
        if client.verify_connection():
            logger.info("Connection validated successfully.")
            self.validated_ip = ip
            self.accept()
        else:
            logger.error(f"Failed to connect to TSX at {ip}")
            QMessageBox.critical(self, "Connection Failed", 
                                 f"Could not connect to TSX at {ip}:3040.\nEnsure TSX is running and the TCP Server is listening.")
            self.connect_btn.setEnabled(True)
            self.connect_btn.setText("Connect & Validate")
