import math
from datetime import datetime, timedelta

import erfa
import numpy as np
import pytest

from math_engine import (ARCMIN_PER_RADIAN, MathEngine, Observation, Site,
                         SIDEREAL_RATE_RAD_PER_SEC, _rotate)

NORTH_SITE = Site(38.2015, -105.3135278, 2742.0)
SOUTH_SITE = Site(-31.27, 149.06, 1165.0)
WHEN = datetime(2026, 11, 7, 3, 7, 52)


def hadec_vector(ha_deg, dec_deg):
    ha, dec = math.radians(ha_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ha), -math.cos(dec) * math.sin(ha), math.sin(dec)])


def axis_with_error(alt_arcmin, az_arcmin, hemisphere=1.0):
    axis = np.array([alt_arcmin / ARCMIN_PER_RADIAN, az_arcmin / ARCMIN_PER_RADIAN, hemisphere])
    return axis / np.linalg.norm(axis)


def circle_about(axis, ha_deg, dec_deg, rotations_deg):
    start = hadec_vector(ha_deg, dec_deg)
    return [_rotate(start, axis, math.radians(angle)) for angle in rotations_deg]


def test_site_pressure_falls_with_elevation():
    assert Site(0.0, 0.0, 0.0).pressure_hpa == pytest.approx(1013.25)
    assert NORTH_SITE.pressure_hpa == pytest.approx(724.4, abs=0.1)


def test_observed_vector_matches_tonights_frame_header():
    # Frame 9449: LST 23:11:57, solved 16h40m51s +71°13'22" J2000 at this site.
    engine = MathEngine()
    observation = Observation(250.2125, 71.2227778, datetime(2026, 11, 7, 3, 7, 52, 45000))

    vector = engine.observed_vector(observation, NORTH_SITE)

    hour_angle_hours = math.degrees(math.atan2(-vector[1], vector[0])) / 15.0
    dec = math.degrees(math.asin(vector[2]))
    # LST 23.199h minus J2000 RA 16.681h is 6.518h. At this RA and Dec, precession
    # since J2000 lowers RA by about 0.005h, which raises the hour angle.
    assert hour_angle_hours == pytest.approx(6.521, abs=0.002)
    assert dec == pytest.approx(71.2, abs=0.1)


def test_observed_vector_includes_precession():
    # A frame solved exactly on the J2000 pole is about 9' from the pole of date in 2026.
    engine = MathEngine()
    vector = engine.observed_vector(Observation(0.0, 90.0, WHEN), Site(38.0, -105.0, 0.0, temperature_c=10.0))
    distance_arcmin = math.degrees(math.acos(vector[2])) * 60.0
    assert distance_arcmin == pytest.approx(9.0, abs=1.5)


@pytest.mark.parametrize("site,hemisphere", [(NORTH_SITE, 1.0), (SOUTH_SITE, -1.0)])
def test_fit_mount_axis_recovers_axis_from_any_scope_dec(site, hemisphere):
    engine = MathEngine()
    axis = axis_with_error(20.0, -15.0, hemisphere)
    for dec in (-20.0, 20.0, 60.0):
        vectors = circle_about(axis, 40.0, dec, [-15.0, 15.0, 0.0])
        fitted = engine.fit_mount_axis(vectors, site)
        assert fitted == pytest.approx(axis, abs=1e-9)


def test_fit_mount_axis_rejects_collinear_points():
    engine = MathEngine()
    vector = hadec_vector(0.0, 60.0)
    with pytest.raises(ValueError):
        engine.fit_mount_axis([vector, vector, vector], NORTH_SITE)


def test_fit_mount_axis_requires_three_points():
    with pytest.raises(ValueError):
        MathEngine().fit_mount_axis([hadec_vector(0.0, 60.0)], NORTH_SITE)


def test_swept_angle_measures_rotation_about_axis():
    axis = axis_with_error(20.0, -15.0)
    vectors = circle_about(axis, 40.0, 71.0, [-15.0, 15.0, 0.0])
    assert MathEngine().swept_angle_deg(vectors, axis) == pytest.approx(30.0, abs=1e-6)


def test_polar_error_signs_and_mount_rotation():
    error = MathEngine().polar_error(axis_with_error(20.0, -15.0), NORTH_SITE)
    assert error.alt_arcmin == pytest.approx(20.0, abs=1e-3)
    assert error.az_arcmin == pytest.approx(-15.0, abs=1e-3)
    assert error.mount_az_arcmin == pytest.approx(-15.0 / math.cos(math.radians(38.2015)), abs=1e-3)
    assert error.total_arcmin == pytest.approx(25.0, abs=1e-3)


def test_polar_error_is_zero_at_either_pole():
    engine = MathEngine()
    for pole, site in ((np.array([0.0, 0.0, 1.0]), NORTH_SITE), (np.array([0.0, 0.0, -1.0]), SOUTH_SITE)):
        assert engine.polar_error(pole, site).total_arcmin == pytest.approx(0.0, abs=1e-9)


def test_tracked_vector_moves_westward_at_sidereal_rate():
    start = hadec_vector(0.0, 60.0)
    after = MathEngine().tracked_vector(start, np.array([0.0, 0.0, 1.0]), 3600.0)
    expected_ha = math.degrees(SIDEREAL_RATE_RAD_PER_SEC * 3600.0)
    assert after == pytest.approx(hadec_vector(expected_ha, 60.0), abs=1e-12)


def test_tracked_vector_uses_same_sense_for_a_southward_axis():
    engine = MathEngine()
    start = hadec_vector(0.0, -60.0)
    north = engine.tracked_vector(start, np.array([0.0, 0.0, 1.0]), 600.0)
    south = engine.tracked_vector(start, np.array([0.0, 0.0, -1.0]), 600.0)
    assert north == pytest.approx(south, abs=1e-12)


@pytest.mark.parametrize("site,hemisphere", [(NORTH_SITE, 1.0), (SOUTH_SITE, -1.0)])
def test_positive_knob_rotations_raise_axis_and_move_it_east(site, hemisphere):
    engine = MathEngine()
    pole = np.array([0.0, 0.0, hemisphere])

    raised = engine.polar_error(engine.apply_knob_rotation(pole, 10.0 / ARCMIN_PER_RADIAN, 0.0, site), site)
    moved = engine.polar_error(engine.apply_knob_rotation(pole, 0.0, 10.0 / ARCMIN_PER_RADIAN, site), site)

    assert raised.alt_arcmin == pytest.approx(10.0, abs=1e-3)
    assert raised.az_arcmin == pytest.approx(0.0, abs=1e-3)
    assert moved.mount_az_arcmin == pytest.approx(10.0, abs=1e-3)
    # An azimuth turn carries the axis along a small circle, so it dips very slightly.
    assert moved.alt_arcmin == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("alt_arcmin,az_arcmin", [(10.0, -5.0), (-180.0, 240.0)])
def test_knob_rotation_recovers_small_and_multi_degree_turns(alt_arcmin, az_arcmin):
    engine = MathEngine()
    start = hadec_vector(60.0, 60.0)
    alt, az = alt_arcmin / ARCMIN_PER_RADIAN, az_arcmin / ARCMIN_PER_RADIAN
    moved = engine.apply_knob_rotation(start, alt, az, NORTH_SITE)

    solved_alt, solved_az, _ = engine.knob_rotation(start, moved, NORTH_SITE)

    assert solved_alt * ARCMIN_PER_RADIAN == pytest.approx(alt_arcmin, abs=1e-3)
    assert solved_az * ARCMIN_PER_RADIAN == pytest.approx(az_arcmin, abs=1e-3)


def test_knob_rotation_flags_pointing_in_the_prime_vertical():
    engine = MathEngine()
    near_zenith = hadec_vector(0.0, NORTH_SITE.latitude_deg + 1.0)
    away_from_it = hadec_vector(0.0, 85.0)

    _, _, poor = engine.knob_rotation(near_zenith, near_zenith, NORTH_SITE)
    _, _, good = engine.knob_rotation(away_from_it, away_from_it, NORTH_SITE)

    assert poor > 10.0 > good


def test_jog_arcmin_scales_to_on_sky_distance():
    engine = MathEngine()
    assert engine.jog_arcmin(30.0, 60.0) == pytest.approx(900.0)
    assert engine.jog_arcmin(-15.0, 0.0) == pytest.approx(-900.0)


def test_jog_arcmin_refuses_near_the_pole():
    engine = MathEngine()
    for dec in (86.0, -86.0):
        with pytest.raises(ValueError):
            engine.jog_arcmin(30.0, dec)


def test_measure_knob_turn_removes_tracking():
    engine = MathEngine()
    site = NORTH_SITE
    before_vector = hadec_vector(60.0, 60.0)
    elapsed = 45.0
    tracked = engine.tracked_vector(before_vector, np.array([0.0, 0.0, 1.0]), elapsed)
    after_vector = engine.apply_knob_rotation(tracked, 12.0 / ARCMIN_PER_RADIAN, -7.0 / ARCMIN_PER_RADIAN, site)

    before = Observation(*to_j2000(before_vector, WHEN, site), WHEN)
    later = WHEN + timedelta(seconds=elapsed)
    after = Observation(*to_j2000(after_vector, later, site), later)

    alt, az = engine.measure_knob_turn(before, after, site)
    assert alt == pytest.approx(12.0, abs=0.05)
    assert az == pytest.approx(-7.0, abs=0.05)


def to_j2000(vector, when, site):
    seconds = when.second + when.microsecond / 1e6
    utc1, utc2 = erfa.dtf2d("UTC", when.year, when.month, when.day, when.hour, when.minute, seconds)
    ra, dec = erfa.atoc13("H", math.atan2(-vector[1], vector[0]), math.asin(vector[2]), utc1, utc2, 0.0,
                          math.radians(site.longitude_deg), math.radians(site.latitude_deg), site.elevation_m,
                          0.0, 0.0, site.pressure_hpa, site.temperature_c, site.relative_humidity, 0.55)
    return math.degrees(ra), math.degrees(dec)
