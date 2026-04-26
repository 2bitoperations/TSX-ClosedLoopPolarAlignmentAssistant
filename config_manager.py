import json
import os
from typing import Any, Optional

CONFIG_FILE = "config.json"

class ConfigManager:
    def __init__(self):
        self.config_path = CONFIG_FILE
        self._config = self._load()

    def _load(self) -> dict:
        if not os.path.exists(self.config_path):
            return {}
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}

    def _save(self):
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(self._config, f, indent=4)

    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)

    def set(self, key: str, value: Any):
        self._config[key] = value
        self._save()

    def delete(self, key: str):
        if key in self._config:
            del self._config[key]
            self._save()

    def reset_mount_calibration(self):
        """Safely deletes only the mount calibration constants."""
        self.delete("azimuth_arcmin_per_turn")
        self.delete("altitude_arcmin_per_turn")
