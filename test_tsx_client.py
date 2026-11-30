import pytest
from datetime import datetime
from unittest.mock import patch, MagicMock

import numpy as np
from astropy.io import fits

from tsx_client import PLATE_SOLVE_TIMEOUT_S, TSXClient

@patch('tsx_client.socket.create_connection')
def test_verify_connection_success(mock_create_connection):
    # Setup mock socket
    mock_socket = MagicMock()
    mock_create_connection.return_value.__enter__.return_value = mock_socket
    
    # Mock response from TSX
    mock_socket.recv.return_value = b'Connected: TSX Version 10.5.0|No error. Error = 0.'
    
    client = TSXClient('smudgefinder-mini', 3040)
    assert client.verify_connection() is True
    
    # Ensure create_connection was called instead of hardcoded AF_INET socket
    mock_create_connection.assert_called_once_with(('smudgefinder-mini', 3040), timeout=10.0)
    
    # Verify the payload sent doesn't use 'new Application()'
    send_calls = mock_socket.sendall.call_args_list
    assert len(send_calls) == 1
    sent_payload = send_calls[0][0][0].decode('utf-8')
    assert "Application.version" in sent_payload
    assert "new Application()" not in sent_payload

@patch('tsx_client.socket.create_connection')
def test_capture_image_success(mock_create_connection):
    mock_socket = MagicMock()
    mock_create_connection.return_value.__enter__.return_value = mock_socket
    
    # Mock successful JSON response from TSX
    mock_socket.recv.return_value = b'{"success": true, "path": "/tmp/test.fit"}'
    
    client = TSXClient('smudgefinder-mini', 3040)
    result = client.capture_image()
    
    assert result == "/tmp/test.fit"
    
    # Verify the payload sent doesn't use 'new ccdsoftCamera()'
    send_calls = mock_socket.sendall.call_args_list
    assert len(send_calls) == 1
    sent_payload = send_calls[0][0][0].decode('utf-8')
    assert "var cam = ccdsoftCamera;" in sent_payload
    assert "new ccdsoftCamera()" not in sent_payload

@pytest.mark.parametrize("arcmin,direction", [(450.0, "East"), (-450.0, "West")])
@patch('tsx_client.socket.create_connection')
def test_jog_ra_sends_arcminutes(mock_create_connection, arcmin, direction):
    mock_socket = MagicMock()
    mock_create_connection.return_value.__enter__.return_value = mock_socket
    mock_socket.recv.return_value = b'{"success": true}'
    
    assert TSXClient('smudgefinder-mini', 3040).jog_ra(arcmin) is True
    
    sent_payload = mock_socket.sendall.call_args[0][0].decode('utf-8')
    assert f'tel.Jog(450.0, "{direction}");' in sent_payload

@patch('tsx_client.socket.create_connection')
def test_set_tracking_requests_sidereal_rate(mock_create_connection):
    mock_socket = MagicMock()
    mock_create_connection.return_value.__enter__.return_value = mock_socket
    mock_socket.recv.return_value = b'{"success": true}'
    
    assert TSXClient('smudgefinder-mini', 3040).set_tracking(True) is True
    
    sent_payload = mock_socket.sendall.call_args[0][0].decode('utf-8')
    assert "tel.SetTracking(1, 1, 0.0, 0.0);" in sent_payload

def test_get_exposure_info_reads_mid_exposure_time_and_site(tmp_path):
    path = tmp_path / "frame.fit"
    header = fits.Header()
    header["DATE-OBS"] = "2026-11-07T03:07:51.045"
    header["EXPTIME"] = 2.0
    header["OBSGEO-B"] = 38.2015
    header["OBSGEO-L"] = -105.313527777778
    header["OBSGEO-H"] = 2742.0
    fits.PrimaryHDU(data=np.zeros((2, 2), dtype=np.uint16), header=header).writeto(path)
    
    info = TSXClient('localhost', 3040).get_exposure_info(str(path))
    
    assert info.utc_mid == datetime(2026, 11, 7, 3, 7, 52, 45000)
    assert info.latitude_deg == pytest.approx(38.2015)
    assert info.longitude_deg == pytest.approx(-105.3135278)
    assert info.elevation_m == pytest.approx(2742.0)

def test_get_exposure_info_reports_missing_file_as_none(tmp_path):
    assert TSXClient('localhost', 3040).get_exposure_info(str(tmp_path / "missing.fit")) is None


@patch('tsx_client.socket.create_connection')
def test_plate_solve_gives_up_after_short_timeout(mock_create_connection):
    import socket
    mock_create_connection.return_value.__enter__.return_value.recv.side_effect = socket.timeout

    client = TSXClient('smudgefinder-mini', 3040)
    assert client.plate_solve('/tmp/test.fit') is None
    assert PLATE_SOLVE_TIMEOUT_S == 15.0
    mock_create_connection.assert_called_once_with(('smudgefinder-mini', 3040), timeout=15.0)


@pytest.mark.parametrize("reply", [
    b"NG|Another socket command is still in progress. Error = 219",
    b"Error: Another script is running!|No error. Error = 0.",
])
@patch('tsx_client.socket.create_connection')
def test_busy_replies_mark_tsx_as_stuck(mock_create_connection, reply):
    # Both replies seen on 2026-11-28 after a plate solve outlived our timeout.
    mock_create_connection.return_value.__enter__.return_value.recv.return_value = reply
    client = TSXClient('smudgefinder-mini', 3040)
    assert client.capture_image() is None
    assert client.is_stuck


@patch('tsx_client.time.sleep')
@patch('tsx_client.socket.create_connection')
def test_wait_until_idle_polls_until_tsx_answers(mock_create_connection, mock_sleep):
    recv = mock_create_connection.return_value.__enter__.return_value.recv
    recv.side_effect = [b"NG|Another socket command is still in progress. Error = 219",
                        b"Error: Another script is running!|No error. Error = 0.",
                        b"14036|No error. Error = 0."]
    client = TSXClient('smudgefinder-mini', 3040)
    assert client.wait_until_idle(max_wait_s=60.0, poll_s=3.0) is True
    assert recv.call_count == 3
    assert not client.is_stuck


@patch('tsx_client.socket.create_connection')
def test_get_mount_state_parses_position_and_flags(mock_create_connection):
    mock_create_connection.return_value.__enter__.return_value.recv.return_value = (
        b'{"connected":1,"ra":23.17989,"dec":89.86538,"az":0.0054,"alt":29.12,"tracking":1,'
        b'"raRate":0,"decRate":0,"inLimit":0,"lastSlewError":0}|No error. Error = 0.')
    state = TSXClient('smudgefinder-mini', 3040).get_mount_state()
    assert state.dec_deg == pytest.approx(89.86538)
    assert state.ra_hours == pytest.approx(23.17989)
    assert state.tracking is True and state.in_limit is False


@patch('tsx_client.socket.create_connection')
def test_get_mount_state_tolerates_driver_without_limit_flag(mock_create_connection):
    # Seen live: IsInLimit throws "command failed. Error = 206" on this mount's driver.
    mock_create_connection.return_value.__enter__.return_value.recv.return_value = (
        b'{"connected":true,"ra":17.6,"dec":77.18,"az":1.0,"alt":30.0,"tracking":true,"raRate":0,'
        b'"decRate":0,"inLimit":null,"missing":"inLimit: command failed. Error = 206.; ",'
        b'"lastSlewError":0}|No error. Error = 0.')
    state = TSXClient('smudgefinder-mini', 3040).get_mount_state()
    assert state.dec_deg == pytest.approx(77.18)
    assert state.in_limit is None and state.tracking is True
    assert "in limit n/a" in state.describe()


@patch('tsx_client.socket.create_connection')
def test_get_mount_state_script_guards_every_optional_property(mock_create_connection):
    conn = mock_create_connection.return_value.__enter__.return_value
    conn.recv.return_value = b'{"connected":false}|No error. Error = 0.'
    TSXClient('smudgefinder-mini', 3040).get_mount_state()
    script = conn.sendall.call_args[0][0].decode()
    assert 'opt("inLimit"' in script and "catch (e)" in script


@patch('tsx_client.socket.create_connection')
def test_get_mount_state_is_none_when_mount_disconnected(mock_create_connection):
    mock_create_connection.return_value.__enter__.return_value.recv.return_value = b'{"connected":0}|No error. Error = 0.'
    assert TSXClient('smudgefinder-mini', 3040).get_mount_state() is None


def test_exposure_info_reads_what_the_mount_reported(tmp_path):
    # Values from frame 00004405, 2026-11-28.
    path = tmp_path / "frame.fit"
    header = fits.Header()
    header["DATE-OBS"] = "2026-11-29T05:34:20.798"
    header["EXPTIME"] = 2.0
    header["OBSGEO-B"] = 29.1552744366667
    header["OBSGEO-L"] = -95.7367051916667
    header["OBSGEO-H"] = 12.873
    header["OBJCTRA"] = "23 10 47.607"
    header["OBJCTDEC"] = "+89 51 55.37"
    header["TELEHA"] = "-11 29 18.83"
    header["BTP"] = 1
    fits.PrimaryHDU(data=np.zeros((2, 2), dtype=np.uint16), header=header).writeto(path)

    info = TSXClient('localhost', 3040).read_exposure_info(str(path))

    assert info.mount_ra_hours == pytest.approx(23 + 10 / 60 + 47.607 / 3600)
    assert info.mount_dec_deg == pytest.approx(89 + 51 / 60 + 55.37 / 3600)
    assert info.mount_ha_hours == pytest.approx(-(11 + 29 / 60 + 18.83 / 3600))
    assert info.beyond_pole is True


@patch('tsx_client.socket.create_connection')
def test_move_focuser_sends_absolute_target_and_returns_position(mock_create_connection):
    sock = mock_create_connection.return_value.__enter__.return_value
    sock.recv.return_value = b'{"success":true,"position":31150}|No error. Error = 0.'
    assert TSXClient('smudgefinder-mini', 3040).move_focuser_to(31150) == 31150.0
    sent = sock.sendall.call_args[0][0].decode()
    assert "var delta = 31150 - c.focPosition;" in sent and "c.focMoveOut(delta)" in sent


@patch('tsx_client.socket.create_connection')
def test_focuser_position_is_none_without_a_focuser(mock_create_connection):
    mock_create_connection.return_value.__enter__.return_value.recv.return_value = b'{"connected":0}|No error. Error = 0.'
    assert TSXClient('smudgefinder-mini', 3040).get_focuser_position() is None


@patch('tsx_client.socket.create_connection')
def test_focuser_scripts_catch_errors(mock_create_connection):
    # An uncaught script exception opens TSX's Script Debugger and freezes the TCP server.
    conn = mock_create_connection.return_value.__enter__.return_value
    conn.recv.return_value = b'{"connected":0,"error":"Error = 206."}|No error. Error = 0.'
    client = TSXClient('smudgefinder-mini', 3040)
    assert client.get_focuser_position() is None
    assert "catch (e)" in conn.sendall.call_args[0][0].decode()
    conn.recv.return_value = b'{"success":false,"error":"Error = 206."}|No error. Error = 0.'
    assert client.move_focuser_to(100) is None
    assert "catch (e)" in conn.sendall.call_args[0][0].decode()
