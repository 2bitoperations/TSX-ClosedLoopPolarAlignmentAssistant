import pytest
from tsx_client import TSXClient
import os

# These are live tests that actually connect to the hardware and slew the mount.
# They only run when TSX_LIVE_TESTS=1 is set in the environment.

HOST = 'smudgefinder-mini'
PORT = 3040

pytestmark = pytest.mark.skipif(
    os.environ.get("TSX_LIVE_TESTS") != "1",
    reason="Live hardware test: set TSX_LIVE_TESTS=1 to run",
)

@pytest.fixture(scope="module")
def client():
    """Returns a connected TSXClient or skips the test module if unavailable."""
    client = TSXClient(HOST, PORT)
    if not client.verify_connection():
        pytest.skip(f"Could not connect to live TSX instance at {HOST}:{PORT}")
    return client

def test_live_verify_connection(client):
    assert client.verify_connection() is True

def test_live_capture_and_plate_solve(client):
    # Clear any subframe before capture
    assert client.clear_subframe() is True
    
    # Take an image
    img_path = client.capture_image()
    assert img_path is not None
    assert isinstance(img_path, str)
    # The file path is returned by TSX, it should be a .fit file.
    assert img_path.lower().endswith(".fit") or img_path.lower().endswith(".fits")
    
    # Plate solve the captured image
    solve_result = client.plate_solve(img_path)
    if solve_result is not None:
        assert "ra" in solve_result
        assert "dec" in solve_result
        assert "scale" in solve_result
    else:
        print(f"Plate solve failed (expected if camera is capped or no stars): {img_path}")

def test_live_subframe_capture(client):
    # Set a subframe (e.g., 100x100 at center or offset)
    assert client.set_subframe(100, 100, 200, 200) is True
    
    # Take an image
    img_path = client.capture_image()
    assert img_path is not None
    
    # Restore full frame
    assert client.clear_subframe() is True

def test_live_jog_ra(client):
    """Jogs the mount by a tiny amount (9 arcminutes on the sky)"""
    assert client.jog_ra(9.0) is True
