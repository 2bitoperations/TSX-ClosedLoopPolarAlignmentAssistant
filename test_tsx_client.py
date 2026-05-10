import pytest
from unittest.mock import patch, MagicMock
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
