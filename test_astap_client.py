import os
import stat
import time

import pytest

from astap_client import AstapClient, AstapSetup, find_astap, database_names

SOLVED_INI = """PLTSOLVD=T
CRVAL1=325.8429166
CRVAL2=79.4561111
CDELT1=-0.000586
CDELT2=0.000586
CROTA1=54.3
CROTA2=54.3
"""


def fake_astap(tmp_path, body):
    """A stand-in for astap_cli that records its arguments and runs body."""
    script = tmp_path / "astap_cli"
    script.write_text("#!/bin/sh\n"
                      f'echo "$@" > "{tmp_path}/args"\n'
                      'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && OUT="$2"; shift; done\n'
                      + body)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def database(tmp_path, name="d50"):
    folder = tmp_path / "db"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}_0101.1476").write_bytes(b"")
    return str(folder)


def test_finds_configured_executable_and_database(tmp_path):
    setup = find_astap(fake_astap(tmp_path, ""), database(tmp_path))
    assert setup.usable
    assert setup.databases == ["d50"]


def test_database_next_to_the_executable_is_found(tmp_path):
    exe = fake_astap(tmp_path, "")
    (tmp_path / "d20_0101.1476").write_bytes(b"")
    setup = find_astap(exe, None)
    assert setup.database_dir == str(tmp_path)
    assert setup.databases == ["d20"]


def test_folder_without_database_files_is_not_usable(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert database_names(str(empty)) == []
    setup = find_astap(fake_astap(tmp_path, ""), str(empty))
    assert setup.database_dir != str(empty)


def test_solution_is_read_from_the_ini(tmp_path):
    exe = fake_astap(tmp_path, f'cat > "$OUT.ini" <<EOF\n{SOLVED_INI}EOF\n')
    client = AstapClient(AstapSetup(exe, database(tmp_path), ["d50"]))
    result = client.plate_solve("/frames/x.fit")
    assert result["ra"] == pytest.approx(325.8429166 / 15.0)
    assert result["dec"] == pytest.approx(79.4561111)
    assert result["scale"] == pytest.approx(2.11, abs=0.01)
    args = (tmp_path / "args").read_text().split()
    assert args[args.index("-r") + 1] == "180"
    assert "-ra" not in args


def test_position_hint_is_passed_as_hours_and_south_pole_distance(tmp_path):
    exe = fake_astap(tmp_path, f'cat > "$OUT.ini" <<EOF\n{SOLVED_INI}EOF\n')
    client = AstapClient(AstapSetup(exe, database(tmp_path), ["d50"]))
    client.plate_solve("/frames/x.fit", position_hint=(325.8429, 79.4561), fov_deg=0.61)
    args = (tmp_path / "args").read_text().split()
    assert float(args[args.index("-ra") + 1]) == pytest.approx(21.72286, abs=1e-5)
    assert float(args[args.index("-spd") + 1]) == pytest.approx(169.4561)
    assert args[args.index("-r") + 1] == "15"
    assert float(args[args.index("-fov") + 1]) == pytest.approx(0.61)


def test_unsolved_frame_returns_none(tmp_path):
    exe = fake_astap(tmp_path, 'printf "PLTSOLVD=F\\nERROR=No solution found!\\n" > "$OUT.ini"\nexit 1\n')
    client = AstapClient(AstapSetup(exe, database(tmp_path), ["d50"]))
    assert client.plate_solve("/frames/x.fit") is None


def test_slow_solve_is_killed_at_the_timeout(tmp_path):
    exe = fake_astap(tmp_path, "sleep 30\n")
    client = AstapClient(AstapSetup(exe, database(tmp_path), ["d50"]), timeout=0.5)
    started = time.monotonic()
    assert client.plate_solve("/frames/x.fit") is None
    assert time.monotonic() - started < 5.0
