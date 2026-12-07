import stat

import pytest
from astropy.io import fits

from astrometry_client import AstrometryClient, AstrometrySetup, find_astrometry, index_files


def write_wcs(path, ra=325.8429166, dec=79.4561111, scale_arcsec=2.11):
    header = fits.Header()
    header["CRVAL1"] = ra
    header["CRVAL2"] = dec
    cd = scale_arcsec / 3600.0
    header["CD1_1"], header["CD1_2"], header["CD2_1"], header["CD2_2"] = 0.0, cd, -cd, 0.0  # Rotated 90°
    fits.PrimaryHDU(header=header).writeto(path)


def fake_solve_field(tmp_path, body):
    """A stand-in for solve-field that records its arguments and runs body with $DIR and $OUT set."""
    script = tmp_path / "solve-field"
    script.write_text("#!/bin/sh\n"
                      f'echo "$@" >> "{tmp_path}/args"\n'
                      'while [ $# -gt 0 ]; do\n'
                      '  [ "$1" = "--dir" ] && DIR="$2"; [ "$1" = "--out" ] && OUT="$2"\n'
                      '  [ "$1" = "--config" ] && cp "$2" "' + str(tmp_path) + '/cfg"; shift\n'
                      'done\n' + body)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def indexes(tmp_path):
    folder = tmp_path / "indexes"
    folder.mkdir(exist_ok=True)
    (folder / "index-4107.fits").write_bytes(b"")
    (folder / "index-5203-00.fits").write_bytes(b"")
    return str(folder)


def calls(tmp_path):
    return [line.split() for line in (tmp_path / "args").read_text().splitlines()]


def args(tmp_path):
    return calls(tmp_path)[-1]


def test_finds_configured_executable_and_index_folder(tmp_path):
    setup = find_astrometry(fake_solve_field(tmp_path, ""), indexes(tmp_path))
    assert setup.usable
    assert setup.index_count == 2


def test_folder_without_index_files_is_not_used(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert index_files(str(empty)) == []
    setup = find_astrometry(fake_solve_field(tmp_path, ""), str(empty))
    assert setup.index_dir != str(empty)


def test_solution_is_read_from_the_wcs_file(tmp_path):
    wcs = tmp_path / "solution.wcs"
    write_wcs(wcs)
    exe = fake_solve_field(tmp_path, f'cp "{wcs}" "$DIR/$OUT.wcs"\n')
    client = AstrometryClient(AstrometrySetup(exe, indexes(tmp_path), 2))
    result = client.plate_solve("/frames/x.fit", scale_hint=2.11)
    assert result["ra"] == pytest.approx(325.8429166 / 15.0)
    assert result["dec"] == pytest.approx(79.4561111)
    assert result["scale"] == pytest.approx(2.11)

    a = args(tmp_path)
    assert a[0] == "/frames/x.fit"
    assert "--crpix-center" in a and "--no-verify" in a and "--guess-scale" not in a
    assert a[a.index("--scale-units") + 1] == "arcsecperpix"
    assert float(a[a.index("--scale-low") + 1]) < 2.11 < float(a[a.index("--scale-high") + 1])
    assert "--ra" not in a  # Blind
    assert f"add_path {indexes(tmp_path)}" in (tmp_path / "cfg").read_text()


def test_position_hint_is_passed_in_degrees(tmp_path):
    exe = fake_solve_field(tmp_path, "")
    client = AstrometryClient(AstrometrySetup(exe, indexes(tmp_path), 2))
    client.plate_solve("/frames/x.fit", position_hint=(-34.1571, 79.4561))
    a = args(tmp_path)
    assert float(a[a.index("--ra") + 1]) == pytest.approx(325.8429)
    assert float(a[a.index("--dec") + 1]) == pytest.approx(79.4561)
    assert float(a[a.index("--radius") + 1]) == pytest.approx(15.0)
    assert "--scale-low" not in a  # No scale hint given


def test_a_wrong_scale_falls_back_to_no_scale(tmp_path):
    # Solves only when no scale band is given, like a frame whose configured scale is 25% off.
    wcs = tmp_path / "solution.wcs"
    write_wcs(wcs, scale_arcsec=1.005)
    exe = fake_solve_field(tmp_path, f'tail -1 "{tmp_path}/args" | grep -q -- --scale-low && exit 0\n'
                                     f'cp "{wcs}" "$DIR/$OUT.wcs"\n')
    client = AstrometryClient(AstrometrySetup(exe, indexes(tmp_path), 2))
    result = client.plate_solve("/frames/x.fit", scale_hint=1.25)
    assert result["scale"] == pytest.approx(1.005)
    first, second = calls(tmp_path)
    assert "--scale-low" in first and first[first.index("--cpulimit") + 1] == "5"
    assert "--scale-low" not in second and second[second.index("--cpulimit") + 1] == "15"


def test_a_hinted_solve_is_one_quick_try(tmp_path):
    # The controller retries blind, so a wrong hint must not use the whole budget.
    exe = fake_solve_field(tmp_path, "")
    client = AstrometryClient(AstrometrySetup(exe, indexes(tmp_path), 2))
    assert client.plate_solve("/frames/x.fit", scale_hint=1.0, position_hint=(0.0, 89.0)) is None
    (only,) = calls(tmp_path)
    assert only[only.index("--cpulimit") + 1] == "5"


def test_no_wcs_file_means_no_solution(tmp_path):
    exe = fake_solve_field(tmp_path, 'echo "Did not solve (or no WCS file was written)."\n')
    client = AstrometryClient(AstrometrySetup(exe, indexes(tmp_path), 2))
    assert client.plate_solve("/frames/x.fit") is None


def test_a_hung_solve_is_killed_with_its_children(tmp_path):
    # The child sleep would keep the pipe open, and the call hung, if only solve-field were killed.
    exe = fake_solve_field(tmp_path, f'sleep 30 &\necho $! > "{tmp_path}/child"\nwait\n')
    client = AstrometryClient(AstrometrySetup(exe, indexes(tmp_path), 2), timeout=0.5)
    assert client.plate_solve("/frames/x.fit") is None
