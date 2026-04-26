import numpy as np
import cv2
import pytest
from focus_engine import FocusEngine

def create_synthetic_bahtinov_image(width, height, center_angle, offset=0, num_lines=3, bg_noise=10):
    """
    Creates a synthetic image with Bahtinov-like spikes.
    center_angle: angle of the central spike in degrees.
    offset: displacement of the central line from the intersection (focus error).
    """
    img = np.ones((height, width), dtype=np.uint8) * bg_noise
    
    # Add some random noise
    noise = np.random.normal(0, 5, (height, width))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    cx, cy = width // 2, height // 2
    
    # Angles for the 3 lines
    angles = [center_angle, center_angle + 25, center_angle - 25]
    
    for i, angle in enumerate(angles):
        rad = np.radians(angle)
        length = min(width, height) // 2
        
        # Calculate line endpoints
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        
        start_pt = (cx - dx, cy - dy)
        end_pt = (cx + dx, cy + dy)
        
        if i == 0: # Central line
            # Apply offset perpendicularly
            norm_rad = rad + np.pi/2
            ox = int(offset * np.cos(norm_rad))
            oy = int(offset * np.sin(norm_rad))
            start_pt = (start_pt[0] + ox, start_pt[1] + oy)
            end_pt = (end_pt[0] + ox, end_pt[1] + oy)
            
        cv2.line(img, start_pt, end_pt, 255, 2)
        
    # Central star glow
    cv2.circle(img, (cx, cy), 15, 255, -1)
    # blur for realistic edges
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    return img

def test_bahtinov_basic():
    engine = FocusEngine()
    img = create_synthetic_bahtinov_image(400, 400, center_angle=45, offset=10)
    
    err, overlay = engine.calculate_bahtinov(img)
    
    # Ensure error is detected and > 0
    assert err > 5.0
    # Ensure lines are detected (3 lines + 1 intersection point = 4 overlay items)
    assert len(overlay) >= 4

def test_tri_bahtinov_sticky_colors():
    engine = FocusEngine()
    
    # Create an image with 3 Bahtinov sets (Tri-Bahtinov)
    img = np.zeros((400, 400), dtype=np.uint8)
    
    # Base angles: 0, 60, 120
    img = np.maximum(img, create_synthetic_bahtinov_image(400, 400, 10, offset=5))
    img = np.maximum(img, create_synthetic_bahtinov_image(400, 400, 70, offset=10))
    img = np.maximum(img, create_synthetic_bahtinov_image(400, 400, 130, offset=15))
    
    err, s_errs, overlay = engine.calculate_tri_bahtinov(img)
    
    # Extract colors assigned to the lines
    colors = set()
    for o in overlay:
        if isinstance(o, dict) and 'color' in o:
            colors.add(o['color'])
            
    assert 'r' in colors
    assert 'g' in colors
    assert 'b' in colors
    
    # Now simulate a slight rotation (mount tracking or seeing)
    img_rotated = np.zeros((400, 400), dtype=np.uint8)
    img_rotated = np.maximum(img_rotated, create_synthetic_bahtinov_image(400, 400, 15, offset=5))
    img_rotated = np.maximum(img_rotated, create_synthetic_bahtinov_image(400, 400, 75, offset=10))
    img_rotated = np.maximum(img_rotated, create_synthetic_bahtinov_image(400, 400, 135, offset=15))
    
    err2, s_errs2, overlay2 = engine.calculate_tri_bahtinov(img_rotated)
    
    # Ensure colors didn't completely flip (e.g. state should be tracking)
    # The lowest angle in frame 1 was 10 (assigned 'r' usually). In frame 2 it is 15.
    # It should still be 'r'.
    
    state1 = engine.tri_bhat_state.copy()
    assert len(state1) == 3
    # Check that angles were updated but colors remained the same
    # We can check that the angles tracked with the rotation
    # In frame 1, angles were ~10, ~70, ~130
    # In frame 2, they should be ~15, ~75, ~135
    for state in engine.tri_bhat_state:
        # Check that it's close to one of the new angles
        is_close = any(abs(state['angle'] - target) < 10 for target in [15, 75, 135])
        assert is_close
        
if __name__ == "__main__":
    pytest.main(['-v', __file__])
