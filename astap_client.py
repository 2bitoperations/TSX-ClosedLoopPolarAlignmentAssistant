"""
The interface to ASTAP, a plate solver that runs on this computer.

Unlike TSX's Image Link, an ASTAP solve is a child process we can kill, so a
frame that won't solve costs at most the timeout, and TSX is never left busy.
ASTAP is used when it is found (or configured) along with a star database;
otherwise the app falls back to TSX.
"""
import configparser
import glob
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

ASTAP_TIMEOUT_S = 15.0

# Search radius around a position hint, and the blind radius without one.
HINT_RADIUS_DEG = 15.0
BLIND_RADIUS_DEG = 180.0

EXECUTABLE_NAMES = ["astap_cli", "astap"]
EXECUTABLE_PATHS = [
    "/Applications/ASTAP.app/Contents/MacOS/astap",
    os.path.expanduser("~/Applications/ASTAP.app/Contents/MacOS/astap"),
    "/opt/astap/astap_cli",
    "/opt/astap/astap",
    "/usr/local/bin/astap_cli",
    "/usr/local/bin/astap",
    "/usr/bin/astap_cli",
    "/usr/bin/astap",
]
# The observatory's shared squashfs volume (one folder per database), then where
# the official database packages install: macOS, Linux, and Linux's fallback.
DATABASE_DIRS = ["/srv/astap-databases/d50", "/usr/local/opt/astap", "/opt/astap", "/usr/share/astap/data"]

# Star database files end in .1476 (D80/D50/D20/D05/V50), .290 (G05/V05 wide fields)
# or .001 (W08, very wide fields).
DATABASE_PATTERNS = ["*.1476", "*.290", "*.001"]


@dataclass(frozen=True)
class AstapSetup:
    executable: Optional[str]
    database_dir: Optional[str]
    databases: List[str]  # e.g. ["d50"]

    @property
    def usable(self) -> bool:
        return self.executable is not None and self.database_dir is not None

    def describe(self) -> str:
        if self.usable:
            return f"ASTAP ({', '.join(self.databases).upper()}) at {self.executable}, data in {self.database_dir}"
        if self.executable is None:
            return "ASTAP not found"
        return f"ASTAP found at {self.executable}, but no star database"


def database_names(directory: Optional[str]) -> List[str]:
    """The star databases in a folder, by their prefix (d50_0101.1476 -> d50)."""
    if not directory or not os.path.isdir(directory):
        return []
    names = set()
    for pattern in DATABASE_PATTERNS:
        for path in glob.glob(os.path.join(directory, pattern)):
            names.add(os.path.basename(path).split("_")[0].lower())
    return sorted(names)


def find_astap(executable: Optional[str] = None, database_dir: Optional[str] = None) -> AstapSetup:
    """Looks for ASTAP and a star database, preferring configured paths."""
    found_executable = None
    candidates = [executable] if executable else []
    candidates += [shutil.which(name) for name in EXECUTABLE_NAMES]
    candidates += EXECUTABLE_PATHS
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            found_executable = candidate
            break

    directories = [database_dir] if database_dir else []
    if found_executable:
        directories.append(os.path.dirname(os.path.realpath(found_executable)))
    directories += DATABASE_DIRS
    for directory in directories:
        names = database_names(directory)
        if names:
            return AstapSetup(found_executable, directory, names)
    return AstapSetup(found_executable, None, [])


class AstapClient:
    def __init__(self, setup: AstapSetup, timeout: float = ASTAP_TIMEOUT_S):
        self.setup = setup
        self.timeout = timeout

    def plate_solve(self, local_fits_path: str, scale_hint: Optional[float] = None,
                    position_hint: Optional[tuple] = None,
                    fov_deg: Optional[float] = None) -> Optional[Dict[str, float]]:
        """
        Solves a local FITS file. position_hint is (ra_deg, dec_deg) J2000; without one
        the search is blind. Never trusts the header's RA/Dec, which come from the
        mount and can be far off on an unsynced mount.
        Returns {"ra": hours, "dec": degrees, "scale": arcsec/px}, like TSXClient.
        """
        with tempfile.TemporaryDirectory(prefix="clpa-astap-") as work:
            base = os.path.join(work, "solve")
            command = [self.setup.executable, "-f", local_fits_path, "-o", base,
                       "-d", self.setup.database_dir, "-z", "0"]
            if position_hint is not None:
                ra_deg, dec_deg = position_hint
                command += ["-ra", f"{(ra_deg % 360.0) / 15.0:.6f}", "-spd", f"{dec_deg + 90.0:.6f}",
                            "-r", f"{HINT_RADIUS_DEG:g}"]
            else:
                command += ["-r", f"{BLIND_RADIUS_DEG:g}"]
            command += ["-fov", f"{fov_deg:.4f}" if fov_deg else "0"]

            started = time.monotonic()
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                logger.error(f"ASTAP gave up after {self.timeout:.0f} s (process killed).")
                return None
            except OSError as e:
                logger.error(f"Could not run ASTAP at {self.setup.executable}: {e}")
                return None
            elapsed = time.monotonic() - started

            solution = self._read_ini(base + ".ini")
            if solution is None or solution.get("PLTSOLVD", "F").upper() != "T":
                reason = (solution or {}).get("ERROR") or result.stdout.strip() or result.stderr.strip()
                logger.error(f"ASTAP found no solution in {elapsed:.1f} s (exit {result.returncode}): {reason}")
                return None
            try:
                ra_deg = float(solution["CRVAL1"])
                dec_deg = float(solution["CRVAL2"])
                scale = abs(float(solution["CDELT2"])) * 3600.0
            except (KeyError, ValueError) as e:
                logger.error(f"ASTAP solution unreadable ({e}): {solution}")
                return None
            hint = "blind" if position_hint is None else "hinted"
            logger.info(f"ASTAP solved ({hint}) in {elapsed:.1f} s: RA {ra_deg:.6f}°, Dec {dec_deg:.6f}°, "
                        f"{scale:.3f}\"/px")
            return {"ra": ra_deg / 15.0, "dec": dec_deg, "scale": scale}

    def _read_ini(self, path: str) -> Optional[Dict[str, str]]:
        if not os.path.exists(path):
            return None
        parser = configparser.ConfigParser(strict=False, interpolation=None)
        parser.optionxform = str
        with open(path, encoding="utf-8", errors="replace") as f:
            parser.read_string("[solution]\n" + f.read())
        return dict(parser["solution"])
