import logging
import sys
from datetime import datetime

class MillisecondFormatter(logging.Formatter):
    """
    Custom formatter to enforce [HH:MM:SS.mmm] timestamp format exactly as requested.
    """
    def formatTime(self, record, datefmt=None):
        ct = datetime.fromtimestamp(record.created)
        # Format as [HH:MM:SS.mmm]
        return ct.strftime("[%H:%M:%S.%f]")[:-3] + "]"

    def format(self, record):
        record.message = record.getMessage()
        if self.usesTime():
            record.asctime = self.formatTime(record, self.datefmt)
        # The exact format string we want: "[12:34:56.789] Message"
        s = f"{record.asctime} {record.message}"
        if record.exc_info:
            # Cache the traceback text to avoid converting it multiple times
            # (it's constant anyway)
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            if s[-1:] != "\n":
                s = s + "\n"
            s = s + record.exc_text
        return s

def setup_logger(log_file="tsx_clpa.log"):
    """
    Sets up the root logger to output to both console and file with the specific format.
    """
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Remove any existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = MillisecondFormatter()

    # Console Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.DEBUG) # Let file have more verbose logs if needed later
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger
