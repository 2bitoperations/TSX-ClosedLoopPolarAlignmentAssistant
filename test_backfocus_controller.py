import numpy as np
import pytest
from astropy.io import fits

import test_backfocus_engine as synth
from backfocus_controller import BackfocusController
from backfocus_engine import BackfocusEngine, OpticsSettings


class SimulatedFocuserCamera:
    """TSXClient's focuser and camera, rendering frames from a curved field."""

    def __init__(self, tmp_path, best_focus, position=1000, backlash=0):
        self.tmp_path = tmp_path
        self.best_focus = best_focus
        self.position = position
        self.moves = []
        self.frames = 0

    def get_focuser_position(self):
        return float(self.position)

    def move_focuser_to(self, target):
        self.moves.append(target)
        self.position = target
        return float(target)

    def clear_subframe(self):
        return True

    def capture_image(self):
        path = self.tmp_path / f"frame-{self.frames}.fit"
        self.frames += 1
        header = fits.Header()
        header["FOCPOS"] = float(self.position)
        header["XPIXSZ"] = synth.PIXEL_UM
        fits.PrimaryHDU(synth.render(self.position, self.best_focus), header).writeto(path)
        return str(path)

    def fetch_file(self, path):
        return path


def run(controller):
    results = []
    controller.result_signal.connect(results.append)
    controller.run()
    return results[0] if results else None


def test_sweep_measures_curvature_and_returns_to_the_start(tmp_path):
    camera = SimulatedFocuserCamera(tmp_path, synth.field(curvature_steps=120.0))
    controller = BackfocusController(camera, BackfocusEngine(), synth.OPTICS, step=30, points=11,
                                     frames_dir=str(tmp_path / "kept"))
    result = run(controller)
    assert result.delta_steps == pytest.approx(synth.expected_corner_delta(120.0), abs=2.0)
    assert camera.frames == 11
    # Every sweep move is outward, after one backlash-taking approach from below.
    sweep = camera.moves[1:12]
    assert camera.moves[0] < sweep[0] and all(b > a for a, b in zip(sweep, sweep[1:]))
    assert camera.position == 1000
    assert camera.moves[-2] < camera.moves[-1]


def test_stopping_returns_the_focuser_to_its_start(tmp_path):
    camera = SimulatedFocuserCamera(tmp_path, synth.field())
    controller = BackfocusController(camera, BackfocusEngine(), synth.OPTICS, step=30, points=11,
                                     frames_dir=str(tmp_path / "kept"))
    controller.point_signal.connect(lambda frame: controller.stop() if len(controller.frames) == 3 else None)
    assert run(controller) is None
    assert camera.position == 1000


def test_folder_analysis_matches_a_live_sweep(tmp_path):
    camera = SimulatedFocuserCamera(tmp_path, synth.field(curvature_steps=120.0))
    live = run(BackfocusController(camera, BackfocusEngine(), synth.OPTICS, step=30, points=11,
                                     frames_dir=str(tmp_path / "kept")))
    files = sorted(str(p) for p in tmp_path.glob("frame-*.fit"))[::-1]  # Order must not matter
    replay = run(BackfocusController(None, BackfocusEngine(), synth.OPTICS, files=files))
    assert replay.delta_steps == pytest.approx(live.delta_steps, abs=1e-6)


def test_sweep_frames_are_kept_in_a_folder_named_for_the_spacing(tmp_path):
    camera = SimulatedFocuserCamera(tmp_path, synth.field(curvature_steps=120.0))
    controller = BackfocusController(camera, BackfocusEngine(), synth.OPTICS, step=30, points=11,
                                     spacing_mm=90.6, frames_dir=str(tmp_path / "kept"))
    messages = []
    controller.log_signal.connect(messages.append)
    run(controller)
    assert controller.run_dir.endswith("_90.60mm")
    assert len(list((tmp_path / "kept").glob("*/frame-*.fit"))) == 11
    assert any(m.startswith("Settings: spacing 90.60 mm") for m in messages)
    assert any(m.startswith("Run summary: spacing 90.60 mm") for m in messages)


def test_a_sweep_that_stops_at_the_corners_focus_is_flagged(tmp_path):
    # Start well below focus so the corners' best focus lands at the top end of the sweep.
    camera = SimulatedFocuserCamera(tmp_path, synth.field(curvature_steps=120.0), position=980)
    controller = BackfocusController(camera, BackfocusEngine(), synth.OPTICS, step=20, points=9,
                                     spacing_mm=0.0, frames_dir=str(tmp_path / "kept"))
    messages = []
    controller.log_signal.connect(messages.append)
    run(controller)
    assert any(m.startswith("Unreliable:") for m in messages)
    assert controller.run_dir.endswith("_0.00mm")  # 0 is a real spacing, not "not set"
