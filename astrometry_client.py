"""
The interface to astrometry.net's solve-field, a plate solver that runs on this computer.

astrometry.net reads its own index files (index-4107.fits, index-5203-00.fits, ...),
which ASTAP can't use. Like ASTAP, each solve is a child process (solve-field starts
image2xy and astrometry-engine under it), so a frame that won't solve costs at most
the timeout: the whole process group is killed.
"""
import glob
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from astropy.io import fits

logger = logging.getLogger(__name__)

# solve-field's CPU budgets. A correct hint or scale solves in about 2.5 s (8 cores,
# indexes cached), while a wrong one is searched until its budget runs out.
QUICK_CPU_LIMIT_S = 5    # Hinted, or blind within the scale band
FULL_CPU_LIMIT_S = 15    # Blind with no scale: the last resort
# Wall-clock allowance on top of the CPU budget, mostly for reading indexes from a
# cold disk on the first solve. Past it, solve-field and its children are killed.
STARTUP_ALLOWANCE_S = 10.0

# Search radius around a position hint. Without a hint the search is blind.
HINT_RADIUS_DEG = 15.0
# A scale hint is trusted to within this factor either way.
SCALE_TOLERANCE = 1.2

EXECUTABLE_NAMES = ["solve-field"]
EXECUTABLE_PATHS = [
    "/usr/bin/solve-field",
    "/usr/local/bin/solve-field",
    "/usr/local/astrometry/bin/solve-field",
    "/opt/homebrew/bin/solve-field",
]
# Where packaged index files install: Debian/Ubuntu, the source build, Homebrew.
INDEX_DIRS = [
    "/usr/share/astrometry",
    "/usr/local/astrometry/data",
    "/usr/local/share/astrometry",
    "/opt/homebrew/share/astrometry",
]


@dataclass(frozen=True)
class AstrometrySetup:
    executable: Optional[str]
    index_dir: Optional[str]
    index_count: int

    @property
    def usable(self) -> bool:
        return self.executable is not None and self.index_dir is not None

    def describe(self) -> str:
        if self.usable:
            return (f"astrometry.net ({self.index_count} index files) at {self.executable}, "
                    f"indexes in {self.index_dir}")
        if self.executable is None:
            return "astrometry.net (solve-field) not found"
        return f"astrometry.net found at {self.executable}, but no index files"


def index_files(directory: Optional[str]) -> List[str]:
    """The astrometry.net index files in a folder (index-4107.fits, index-5203-00.fits, ...)."""
    if not directory or not os.path.isdir(directory):
        return []
    return sorted(glob.glob(os.path.join(directory, "index-*.fits")))


def find_astrometry(executable: Optional[str] = None, index_dir: Optional[str] = None) -> AstrometrySetup:
    """Looks for solve-field and a folder of index files, preferring configured paths."""
    found_executable = None
    candidates = [executable] if executable else []
    candidates += [shutil.which(name) for name in EXECUTABLE_NAMES]
    candidates += EXECUTABLE_PATHS
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            found_executable = candidate
            break

    directories = [index_dir] if index_dir else []
    directories += INDEX_DIRS
    for directory in directories:
        files = index_files(directory)
        if files:
            return AstrometrySetup(found_executable, directory, len(files))
    return AstrometrySetup(found_executable, None, 0)


class AstrometryClient:
    def __init__(self, setup: AstrometrySetup, timeout: Optional[float] = None):
        self.setup = setup
        # Wall-clock cap per solve-field run; by default its CPU budget plus the startup allowance.
        self.timeout = timeout

    def plate_solve(self, local_fits_path: str, scale_hint: Optional[float] = None,
                    position_hint: Optional[tuple] = None,
                    fov_deg: Optional[float] = None) -> Optional[Dict[str, float]]:
        """
        Solves a local FITS file. scale_hint is arcsec/px; position_hint is (ra_deg, dec_deg)
        J2000. fov_deg is accepted for parity with ASTAP; the scale hint says the same thing.
        Returns {"ra": hours, "dec": degrees, "scale": arcsec/px}, like TSXClient.

        A hinted solve is one quick try, since the caller falls back to a blind solve.
        A blind solve tries the scale band first, then no scale at all, so a wrong
        configured scale (or a binning change) costs seconds rather than the solve.
        Header RA/Dec are never used: they come from the mount and can be far off.
        """
        if position_hint is not None:
            return self._solve_once(local_fits_path, scale_hint, position_hint, QUICK_CPU_LIMIT_S)
        if scale_hint:
            result = self._solve_once(local_fits_path, scale_hint, None, QUICK_CPU_LIMIT_S)
            if result is not None:
                return result
            logger.warning(f"Nothing found near {scale_hint:.3f}\"/px; solving again with no scale.")
        return self._solve_once(local_fits_path, None, None, FULL_CPU_LIMIT_S)

    def _solve_once(self, local_fits_path: str, scale_hint: Optional[float],
                    position_hint: Optional[tuple], cpu_limit_s: int) -> Optional[Dict[str, float]]:
        with tempfile.TemporaryDirectory(prefix="clpa-astrometry-") as work:
            config_path = os.path.join(work, "astrometry.cfg")
            with open(config_path, "w") as f:
                # inparallel: try every index at once rather than one after another.
                f.write(f"inparallel\nadd_path {self.setup.index_dir}\nautoindex\n")

            command = [self.setup.executable, local_fits_path,
                       "--config", config_path, "--dir", work, "--temp-dir", work, "--out", "solve",
                       "--overwrite", "--no-plots",
                       "--new-fits", "none", "--index-xyls", "none", "--rdls", "none",
                       "--corr", "none", "--match", "none", "--solved", "none",
                       # CRVAL at the image center, as ASTAP and TSX report it.
                       "--crpix-center",
                       # Ignore any WCS already in the header (TSX writes one after an Image Link).
                       # Header RA/Dec and scale are never read unless asked, so the mount can't mislead it.
                       "--no-verify",
                       "--downsample", "2", "--cpulimit", str(cpu_limit_s)]
            if scale_hint:
                command += ["--scale-units", "arcsecperpix",
                            "--scale-low", f"{scale_hint / SCALE_TOLERANCE:.4f}",
                            "--scale-high", f"{scale_hint * SCALE_TOLERANCE:.4f}"]
            if position_hint is not None:
                ra_deg, dec_deg = position_hint
                command += ["--ra", f"{ra_deg % 360.0:.6f}", "--dec", f"{dec_deg:.6f}",
                            "--radius", f"{HINT_RADIUS_DEG:g}"]
            attempt = ("hinted" if position_hint is not None else "blind") + (", scaled" if scale_hint else "")

            started = time.monotonic()
            output = self._run(command, self.timeout or cpu_limit_s + STARTUP_ALLOWANCE_S)
            elapsed = time.monotonic() - started
            if output is None:
                return None

            wcs_path = os.path.join(work, "solve.wcs")
            if not os.path.exists(wcs_path):
                tail = " | ".join(output.strip().splitlines()[-2:])
                logger.info(f"astrometry.net found no solution ({attempt}) in {elapsed:.1f} s: {tail}")
                return None
            try:
                header = fits.getheader(wcs_path)
                ra_deg = float(header["CRVAL1"])
                dec_deg = float(header["CRVAL2"])
                cd = np.array([[header["CD1_1"], header["CD1_2"]], [header["CD2_1"], header["CD2_2"]]], dtype=float)
                scale = float(np.sqrt(abs(np.linalg.det(cd)))) * 3600.0
            except (OSError, KeyError, ValueError, TypeError) as e:
                logger.error(f"astrometry.net solution unreadable ({e}).")
                return None
            logger.info(f"astrometry.net solved ({attempt}) in {elapsed:.1f} s: RA {ra_deg:.6f}°, "
                        f"Dec {dec_deg:.6f}°, {scale:.3f}\"/px")
            return {"ra": ra_deg / 15.0, "dec": dec_deg, "scale": scale}

    def _run(self, command: List[str], timeout: float) -> Optional[str]:
        """Runs solve-field in its own process group, so a timeout kills its children too."""
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, start_new_session=True)
        except OSError as e:
            logger.error(f"Could not run astrometry.net at {self.setup.executable}: {e}")
            return None
        try:
            output, _ = process.communicate(timeout=timeout)
            return output or ""
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            logger.error(f"astrometry.net gave up after {timeout:.0f} s (processes killed).")
            return None
