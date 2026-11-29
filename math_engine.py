import math
from dataclasses import dataclass
from datetime import datetime
from typing import List, Sequence, Tuple

import erfa
import numpy as np

ARCMIN_PER_RADIAN = 180.0 * 60.0 / math.pi
SIDEREAL_DAY_SECONDS = 86164.0905
SIDEREAL_RATE_RAD_PER_SEC = 2.0 * math.pi / SIDEREAL_DAY_SECONDS

# TSX's E/W Jog is an on-sky distance, which TSX turns into an axis rotation
# using the Dec the *mount* reports, as 1/cos(dec). Near 90 that blows up. An
# unsynced mount at home reports ~89.9 (2026-11-28: a 15° request flipped the
# pier side, and the next jog did nothing).
MAX_JOG_ABS_DEC_DEG = 85.0

# A circle fitted through points this close to the axis says little about where
# the axis is, and the error shows up in Phase 3 as a slow drift of the readout.
MIN_AXIS_DISTANCE_DEG = 5.0

# Above this, one knob's motion is barely distinguishable from the other's: the
# scope is close to the plane containing the two adjustment axes (the prime vertical).
POOR_GEOMETRY_CONDITION = 10.0

OBSERVING_WAVELENGTH_MICRONS = 0.55


@dataclass(frozen=True)
class Site:
    latitude_deg: float
    longitude_deg: float  # East positive
    elevation_m: float
    temperature_c: float = 10.0
    relative_humidity: float = 0.5

    @property
    def pressure_hpa(self) -> float:
        """Standard-atmosphere pressure at the site's elevation."""
        return 1013.25 * (1.0 - 2.25577e-5 * self.elevation_m) ** 5.25588


@dataclass(frozen=True)
class Observation:
    ra_j2000_deg: float
    dec_j2000_deg: float
    utc_mid: datetime  # Naive UTC at mid-exposure


@dataclass(frozen=True)
class PolarError:
    """Where the mount's axis sits relative to the celestial pole."""
    alt_arcmin: float  # Positive: axis is above the pole
    az_arcmin: float  # Positive: axis is east of the pole, as an on-sky distance
    mount_az_arcmin: float  # The same error as a rotation of the mount about vertical

    @property
    def total_arcmin(self) -> float:
        return math.hypot(self.alt_arcmin, self.az_arcmin)


def _rotate(vector: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of vector about a unit axis."""
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    return (vector * cos_a + np.cross(axis, vector) * sin_a
            + axis * np.dot(axis, vector) * (1.0 - cos_a))


class MathEngine:
    """
    Polar alignment math in an Earth-fixed frame.

    Vectors are unit vectors in the HA/Dec frame of date: +x is on the meridian
    at HA 0, +y is East (HA -6h), and +z is the true north celestial pole.

    Working here rather than in RA/Dec is what makes tracking harmless: in this
    frame both tracking and RA slews are rotations about the mount's own axis.
    The pointing therefore stays on one circle about that axis no matter how far
    the axis is from the pole, so drift from a misaligned mount cannot bias the
    fit. The site's latitude, not the scope's declination, decides the hemisphere.
    """

    def observed_vector(self, observation: Observation, site: Site) -> np.ndarray:
        """Converts a J2000 solve to the direction the scope physically points."""
        when = observation.utc_mid
        seconds = when.second + when.microsecond / 1e6
        utc1, utc2 = erfa.dtf2d("UTC", when.year, when.month, when.day,
                                when.hour, when.minute, seconds)
        # Handles precession, nutation, aberration, and refraction, offline.
        _, _, hour_angle, dec, _, _ = erfa.atco13(
            math.radians(observation.ra_j2000_deg), math.radians(observation.dec_j2000_deg),
            0.0, 0.0, 0.0, 0.0, utc1, utc2, 0.0,
            math.radians(site.longitude_deg), math.radians(site.latitude_deg), site.elevation_m,
            0.0, 0.0, site.pressure_hpa, site.temperature_c, site.relative_humidity,
            OBSERVING_WAVELENGTH_MICRONS)
        return np.array([math.cos(dec) * math.cos(hour_angle),
                         -math.cos(dec) * math.sin(hour_angle),
                         math.sin(dec)])

    def fit_mount_axis(self, vectors: Sequence[np.ndarray], site: Site) -> np.ndarray:
        """Returns the mount's rotation axis, oriented toward the site's pole."""
        if len(vectors) != 3:
            raise ValueError("Exactly 3 points are required to calculate the mechanical axis.")
        normal = np.cross(vectors[1] - vectors[0], vectors[2] - vectors[0])
        length = np.linalg.norm(normal)
        if length < 1e-12:
            raise ValueError("The points are collinear, cannot calculate the mount axis.")
        axis = normal / length
        return axis if axis[2] * self._hemisphere(site) > 0 else -axis

    def swept_angle_deg(self, vectors: Sequence[np.ndarray], axis: np.ndarray) -> float:
        """The largest rotation about the axis separating any two of the vectors."""
        projected = [v - axis * np.dot(axis, v) for v in vectors]
        largest = 0.0
        for i, first in enumerate(projected):
            for second in projected[i + 1:]:
                cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
                largest = max(largest, math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))
        return largest

    def step_angles_deg(self, vectors: Sequence[np.ndarray], axis: np.ndarray) -> List[float]:
        """The rotation about the axis between each consecutive pair of vectors."""
        projected = [v - axis * np.dot(axis, v) for v in vectors]
        angles = []
        for first, second in zip(projected, projected[1:]):
            cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
            angles.append(math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))
        return angles

    def axis_distance_deg(self, vector: np.ndarray, axis: np.ndarray) -> float:
        """How far the scope points from the mount's axis: 90 minus the Dec in the mount's own frame."""
        return math.degrees(math.acos(float(np.clip(abs(np.dot(vector, axis)), -1.0, 1.0))))

    def polar_error(self, axis: np.ndarray, site: Site) -> PolarError:
        """Splits the axis's offset from the pole into altitude and azimuth."""
        # At either pole, +x points toward the zenith and +y points East.
        alt = math.atan2(axis[0], abs(axis[2]))
        az = math.atan2(axis[1], abs(axis[2]))
        return PolarError(alt_arcmin=alt * ARCMIN_PER_RADIAN,
                          az_arcmin=az * ARCMIN_PER_RADIAN,
                          mount_az_arcmin=az * ARCMIN_PER_RADIAN / math.cos(math.radians(site.latitude_deg)))

    def tracked_vector(self, reference: np.ndarray, axis: np.ndarray, elapsed_seconds: float) -> np.ndarray:
        """Where a scope at reference points after tracking about axis, knobs untouched."""
        northward_axis = axis if axis[2] >= 0 else -axis
        return _rotate(reference, northward_axis, -SIDEREAL_RATE_RAD_PER_SEC * elapsed_seconds)

    def knob_rotation(self, predicted: np.ndarray, measured: np.ndarray, site: Site) -> Tuple[float, float, float]:
        """
        Solves for the altitude and azimuth knob rotations that carry predicted to measured.
        Returns (alt_rad, mount_az_rad, condition_number). Positive alt raises the axis;
        positive az moves it East.
        """
        alt_axis, az_axis = self._knob_axes(site)
        alt, az = 0.0, 0.0
        jacobian = np.zeros((3, 2))
        # Iterated because a multi-degree knob turn is outside the small-angle regime.
        for _ in range(4):
            current = self._apply_knobs(predicted, alt, az, alt_axis, az_axis)
            jacobian = np.column_stack([np.cross(alt_axis, current), np.cross(az_axis, current)])
            step, *_ = np.linalg.lstsq(jacobian, measured - current, rcond=None)
            alt += float(step[0])
            az += float(step[1])
        return alt, az, float(np.linalg.cond(jacobian))

    def apply_knob_rotation(self, axis: np.ndarray, alt_rad: float, az_rad: float, site: Site) -> np.ndarray:
        """Returns the mount axis after the given knob rotations."""
        alt_axis, az_axis = self._knob_axes(site)
        return self._apply_knobs(axis, alt_rad, az_rad, alt_axis, az_axis)

    def measure_knob_turn(self, before: Observation, after: Observation, site: Site) -> Tuple[float, float]:
        """
        Calibration: measures a knob turn between two solves while tracking.
        The axis is taken to be the pole, since it isn't known yet. The resulting
        error is the polar error times the rotation of the sky between the frames,
        which is well under an arcminute for a one-minute gap.
        Returns (alt_arcmin, mount_az_arcmin).
        """
        elapsed = (after.utc_mid - before.utc_mid).total_seconds()
        pole = np.array([0.0, 0.0, 1.0])
        predicted = self.tracked_vector(self.observed_vector(before, site), pole, elapsed)
        alt, az, _ = self.knob_rotation(predicted, self.observed_vector(after, site), site)
        return alt * ARCMIN_PER_RADIAN, az * ARCMIN_PER_RADIAN

    def jog_arcmin(self, axis_rotation_deg: float, dec_deg: float) -> float:
        """
        The signed on-sky E/W Jog amount that rotates the RA axis by the given angle.
        dec_deg must be the Dec the mount reports, since that is what TSX divides by.
        """
        if abs(dec_deg) > MAX_JOG_ABS_DEC_DEG:
            raise ValueError(f"The mount reports Dec {dec_deg:.1f}°, too close to its axis to jog in RA "
                             f"safely (an unsynced mount at home reports about 90°). Move the Dec axis "
                             f"until the mount reports below {MAX_JOG_ABS_DEC_DEG:.0f}°.")
        return axis_rotation_deg * 60.0 * math.cos(math.radians(dec_deg))

    def _hemisphere(self, site: Site) -> float:
        return 1.0 if site.latitude_deg >= 0 else -1.0

    def _knob_axes(self, site: Site) -> Tuple[np.ndarray, np.ndarray]:
        """Unit axes about which a positive rotation raises the axis and moves it East."""
        hemisphere = self._hemisphere(site)
        latitude = math.radians(site.latitude_deg)
        zenith = np.array([math.cos(latitude), 0.0, math.sin(latitude)])
        return np.array([0.0, hemisphere, 0.0]), -hemisphere * zenith

    def _apply_knobs(self, vector: np.ndarray, alt_rad: float, az_rad: float,
                     alt_axis: np.ndarray, az_axis: np.ndarray) -> np.ndarray:
        return _rotate(_rotate(vector, az_axis, az_rad), alt_axis, alt_rad)
