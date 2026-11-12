import math
from datetime import datetime, timedelta

import numpy as np
import pytest

import alignment_controller
from alignment_controller import AlignmentController
from math_engine import ARCMIN_PER_RADIAN, MathEngine, SIDEREAL_RATE_RAD_PER_SEC, Site, _rotate
from test_math_engine import axis_with_error, hadec_vector, to_j2000
from tsx_client import ExposureInfo

SITE = Site(38.2015, -105.3135278, 2742.0)
EPOCH = datetime(2026, 11, 7, 3, 5, 40)
EXPOSURE_SECONDS = 2.0
SOLVE_SECONDS = 1.0
SLEW_DEG_PER_SEC = 5.0
JOG_ACCURACY = 0.95  # Tonight's jogs delivered about 95% of the commanded distance


class FakeClock:
    def __init__(self):
        self.seconds = 0.0

    def sleep(self, seconds):
        self.seconds += seconds


class Config(dict):
    pass


class SimulatedMount:
    """
    The TSXClient interface over an equatorial mount whose axis is `axis`.
    It behaves as tonight's frames showed: E/W jogs are on-sky distances that
    land short, and tracking rotates about the mount's axis, not the pole.
    """

    def __init__(self, clock, axis, ha_deg, dec_deg, noise_arcsec=0.0, seed=1):
        self.clock = clock
        self.axis = axis
        self.pointing = hadec_vector(ha_deg, dec_deg)
        self.updated_at = 0.0
        self.noise_arcsec = noise_arcsec
        self.rng = np.random.default_rng(seed)
        self.jogs = []
        self.frames = {}
        self.fail_solves = 0
        self.fail_header = False
        self.tracking = False
        self.solve_hints = []

    def _track(self):
        elapsed = self.clock.seconds - self.updated_at
        self.pointing = _rotate(self.pointing, self.axis, -SIDEREAL_RATE_RAD_PER_SEC * elapsed)
        self.updated_at = self.clock.seconds

    def turn_knobs(self, alt_arcmin, az_arcmin):
        self._track()
        engine = MathEngine()
        alt, az = alt_arcmin / ARCMIN_PER_RADIAN, az_arcmin / ARCMIN_PER_RADIAN
        self.axis = engine.apply_knob_rotation(self.axis, alt, az, SITE)
        self.pointing = engine.apply_knob_rotation(self.pointing, alt, az, SITE)

    def clear_subframe(self):
        return True

    def set_tracking(self, enable):
        self.tracking = enable
        return True

    def capture_image(self):
        self.clock.seconds += EXPOSURE_SECONDS / 2.0
        self._track()
        mid = EPOCH + timedelta(seconds=self.clock.seconds)
        path = f"frame-{len(self.frames)}.fit"
        self.frames[path] = (self.pointing.copy(), mid)
        self.clock.seconds += EXPOSURE_SECONDS / 2.0
        return path

    def plate_solve(self, path, scale_hint=None):
        self.solve_hints.append(scale_hint)
        self.clock.seconds += SOLVE_SECONDS
        if self.fail_solves > 0:
            self.fail_solves -= 1
            return None
        pointing, mid = self.frames[path]
        ra, dec = to_j2000(pointing, mid, SITE)
        noise = self.rng.normal(0.0, self.noise_arcsec / 3600.0, 2)
        ra += noise[0] / math.cos(math.radians(dec))
        return {"ra": (ra % 360.0) / 15.0, "dec": dec + noise[1], "scale": 4.74}

    def get_exposure_info(self, path):
        if self.fail_header:
            return None
        return ExposureInfo(self.frames[path][1], SITE.latitude_deg, SITE.longitude_deg, SITE.elevation_m)

    def jog_ra(self, arcmin):
        self._track()
        self.jogs.append(arcmin)
        dec = math.asin(self.pointing[2])
        rotation_deg = JOG_ACCURACY * arcmin / 60.0 / math.cos(dec)
        self.pointing = _rotate(self.pointing, self.axis, math.radians(rotation_deg))
        self.clock.seconds += abs(rotation_deg) / SLEW_DEG_PER_SEC
        return True


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(alignment_controller, "time", fake)
    return fake


def make_controller(mount, **config):
    controller = AlignmentController(mount, Config(config), MathEngine())
    controller.instructions = []
    controller.instruction_signal.connect(lambda text, is_error: controller.instructions.append((text, is_error)))
    controller.running = True
    return controller


def fit(mount, **config):
    controller = make_controller(mount, **config)
    assert controller._run_phase_1()
    assert controller._run_phase_2()
    return controller


def error_after(controller, mount):
    reference = controller.measurements[-1]
    measurement = controller._capture_and_solve(attempt_limit=1)
    return controller._current_error(reference, measurement)[0]


POINTINGS = [(6.45 * 15.0, 71.2), (0.0, 60.0), (60.0, 60.0), (0.0, 20.0), (-30.0, 30.0), (-45.0, -10.0)]


@pytest.mark.parametrize("ha_deg,dec_deg", POINTINGS)
def test_fit_recovers_error_at_any_pointing(clock, ha_deg, dec_deg):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), ha_deg, dec_deg)
    error = MathEngine().polar_error(fit(mount).mount_axis, SITE)
    assert error.alt_arcmin == pytest.approx(20.0, abs=0.05)
    assert error.az_arcmin == pytest.approx(-15.0, abs=0.05)


def test_fit_recovers_tonights_real_error_despite_its_drift(clock):
    # Tonight's pointing and roughly the error TPoint measured.
    mount = SimulatedMount(clock, axis_with_error(5.0, -102.0), 6.45 * 15.0, 71.2)
    error = MathEngine().polar_error(fit(mount).mount_axis, SITE)
    assert error.alt_arcmin == pytest.approx(5.0, abs=0.05)
    assert error.az_arcmin == pytest.approx(-102.0, abs=0.05)


def test_fit_is_usable_with_realistic_solve_noise(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 6.45 * 15.0, 71.2, noise_arcsec=1.0)
    error = MathEngine().polar_error(fit(mount).mount_axis, SITE)
    assert error.total_arcmin == pytest.approx(25.0, abs=3.0)


@pytest.mark.parametrize("ha_deg,dec_deg", POINTINGS)
def test_readout_holds_still_for_twenty_minutes_with_mount_untouched(clock, ha_deg, dec_deg):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), ha_deg, dec_deg)
    controller = fit(mount)
    for _ in range(4):
        clock.seconds += 300.0
        error = error_after(controller, mount)
        assert error.alt_arcmin == pytest.approx(20.0, abs=0.1)
        assert error.az_arcmin == pytest.approx(-15.0, abs=0.1)


def test_readout_follows_knob_turns(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 6.45 * 15.0, 71.2)
    controller = fit(mount)

    clock.seconds += 60.0
    mount.turn_knobs(alt_arcmin=-20.0, az_arcmin=0.0)
    error = error_after(controller, mount)
    assert error.alt_arcmin == pytest.approx(0.0, abs=0.1)
    assert error.az_arcmin == pytest.approx(-15.0, abs=0.1)

    clock.seconds += 60.0
    mount.turn_knobs(alt_arcmin=0.0, az_arcmin=15.0 / math.cos(math.radians(SITE.latitude_deg)))
    assert error_after(controller, mount).total_arcmin == pytest.approx(0.0, abs=0.1)


def test_following_the_instructions_converges(clock):
    mount = SimulatedMount(clock, axis_with_error(40.0, 60.0), 60.0, 60.0)
    controller = fit(mount)
    error = error_after(controller, mount)

    text = controller._format_instructions(error, None, None)
    assert "Lower 0° 40.0'" in text
    assert "West 1° 16.3'" in text  # 60' on sky at latitude 38.2

    # One pass leaves a little second-order error, because an azimuth turn carries
    # the axis along a small circle. The readout must report that truthfully, and
    # a second pass, as a user would naturally make, must finish the job.
    for expected_limit_arcmin in (1.0, 0.1):
        mount.turn_knobs(alt_arcmin=-error.alt_arcmin, az_arcmin=-error.mount_az_arcmin)
        error = error_after(controller, mount)
        truth = MathEngine().polar_error(mount.axis, SITE)
        assert error.alt_arcmin == pytest.approx(truth.alt_arcmin, abs=0.05)
        assert error.az_arcmin == pytest.approx(truth.az_arcmin, abs=0.05)
        assert error.total_arcmin < expected_limit_arcmin


def test_instructions_for_axis_below_and_west_of_pole(clock):
    mount = SimulatedMount(clock, axis_with_error(-30.0, -60.0), 60.0, 60.0)
    controller = fit(mount)
    error = error_after(controller, mount)
    text = controller._format_instructions(error, az_rate=2.0, alt_rate=4.0)
    assert "Raise 0° 30.0'" in text
    assert "East 1° 16.3'" in text
    assert "(Turn altitude screw 7.50 turns)" in text
    assert "(Turn azimuth screw 38.17 turns)" in text


def test_default_sweep_is_thirty_degrees_of_axis_rotation(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    fit(mount)
    # At dec 60, 30 axis degrees is 900' on the sky.
    assert mount.jogs == pytest.approx([-450.0, 900.0, -450.0], abs=30.0)


def test_sweep_is_configurable(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    controller = fit(mount, sweep_deg=60.0)
    assert mount.jogs == pytest.approx([-900.0, 1800.0, -900.0], abs=60.0)
    vectors = [m.vector for m in controller.measurements]
    assert MathEngine().swept_angle_deg(vectors, controller.mount_axis) == pytest.approx(57.0, abs=1.0)


@pytest.mark.parametrize("sweep_deg", [5.0, 150.0])
def test_out_of_range_sweep_never_moves_the_mount(clock, sweep_deg):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    controller = make_controller(mount, sweep_deg=sweep_deg)
    assert controller._run_phase_1() is False
    assert mount.jogs == []


def test_failed_preflight_never_moves_the_mount(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    mount.fail_solves = 3
    controller = make_controller(mount)
    assert controller._run_phase_1() is False
    assert mount.jogs == []


def test_unreadable_fits_header_never_moves_the_mount(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    mount.fail_header = True
    controller = make_controller(mount)
    assert controller._run_phase_1() is False
    assert mount.jogs == []


def test_starting_near_the_pole_never_moves_the_mount(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 87.0)
    controller = make_controller(mount)
    controller.run()
    assert mount.jogs == []
    assert controller.instructions[-1][1] is True
    assert "too close to the pole" in controller.instructions[-1][0]


def test_mount_that_barely_moves_is_rejected_rather_than_fitted(clock):
    # The bug that produced tonight's numbers: jogs delivering a 0.5° arc.
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    real_jog = mount.jog_ra
    mount.jog_ra = lambda arcmin: real_jog(arcmin / 60.0)
    controller = make_controller(mount)
    assert controller._run_phase_1()
    assert controller._run_phase_2() is False
    assert "swept only" in controller.instructions[-1][0]


def test_solve_failure_mid_sweep_retries_with_a_jog_and_stays_accurate(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    real_solve = mount.plate_solve
    solves = []

    def fail_second_sweep_point(path, scale_hint=None):
        solves.append(path)
        if len(solves) == 3:  # Pre-flight, P1, then the first attempt at P2
            mount.fail_solves = 1
        return real_solve(path, scale_hint)

    mount.plate_solve = fail_second_sweep_point
    error = MathEngine().polar_error(fit(mount).mount_axis, SITE)

    assert len(mount.jogs) == 4  # The three sweep moves plus the retry
    assert error.alt_arcmin == pytest.approx(20.0, abs=0.05)
    assert error.az_arcmin == pytest.approx(-15.0, abs=0.05)


def test_run_enables_tracking_and_always_reports_finished(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    mount.fail_solves = 99
    controller = make_controller(mount)
    finished = []
    controller.finished_signal.connect(lambda: finished.append(True))
    controller.run()
    assert mount.tracking is True
    assert finished == [True]


def test_scale_hint_reaches_the_solver(clock):
    mount = SimulatedMount(clock, axis_with_error(20.0, -15.0), 90.0, 60.0)
    make_controller(mount, image_scale=4.74)._capture_and_solve()
    assert mount.solve_hints == [4.74]
