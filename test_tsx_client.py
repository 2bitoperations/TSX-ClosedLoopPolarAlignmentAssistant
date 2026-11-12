import pytest
from datetime import datetime
from unittest.mock import patch, MagicMock

import numpy as np
from astropy.io import fits

from tsx_client import TSXClient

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
