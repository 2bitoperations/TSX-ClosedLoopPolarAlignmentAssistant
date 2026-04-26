import sys
import argparse
import logging
from PyQt6.QtWidgets import QApplication, QMessageBox
from logger import setup_logger
from config_manager import ConfigManager
from tsx_client import TSXClient
from ip_dialog import IPDialog
from main_window import MainWindow

def main():
    # Setup logger first
    logger = setup_logger()
    logger.info("Starting TSX Closed-Loop Polar Alignment Assistant...")
    
    # Parse CLI args
    parser = argparse.ArgumentParser(description="TSX Closed-Loop Polar Alignment Assistant")
    parser.add_argument("--ip", type=str, help="IP address of the TSX server (port 3040)")
    args = parser.parse_args()
    
    # Initialize Config
    config_manager = ConfigManager()
    
    app = QApplication(sys.argv)
    
    # Determine IP Address
    tsx_ip = None
    if args.ip:
        tsx_ip = args.ip
        logger.info(f"Using TSX IP from CLI argument: {tsx_ip}")
    else:
        tsx_ip = config_manager.get("tsx_ip")
        if tsx_ip:
            logger.info(f"Using TSX IP from config: {tsx_ip}")
            
    # If we have an IP, quickly validate it in the background or assume it's good until first command.
    if not tsx_ip:
        logger.info("No TSX IP found in CLI or config. Prompting user...")
        dialog = IPDialog()
        if dialog.exec():
            tsx_ip = dialog.validated_ip
            config_manager.set("tsx_ip", tsx_ip)
            logger.info(f"Saved new TSX IP to config: {tsx_ip}")
        else:
            logger.warning("User cancelled IP setup. Exiting.")
            sys.exit(0)
    else:
        # Validate existing IP just to be safe
        client = TSXClient(host=tsx_ip, timeout=5.0)
        logger.info(f"Validating connection to configured IP: {tsx_ip}")
        if not client.verify_connection():
            logger.error(f"Configured IP {tsx_ip} failed validation. Prompting user...")
            dialog = IPDialog()
            dialog.ip_input.setText(tsx_ip)
            if dialog.exec():
                tsx_ip = dialog.validated_ip
                config_manager.set("tsx_ip", tsx_ip)
            else:
                logger.warning("User cancelled IP setup. Exiting.")
                sys.exit(0)

    # Initialize Client
    tsx_client = TSXClient(host=tsx_ip)
    
    # Initialize Main Window
    window = MainWindow(tsx_client, config_manager)
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
