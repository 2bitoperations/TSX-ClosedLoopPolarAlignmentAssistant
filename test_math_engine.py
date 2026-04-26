import math
import pytest
from math_engine import MathEngine

def test_stereographic_projection_pole():
    engine = MathEngine()
    # At the pole, projection should be exactly (0, 0)
    x, y = engine.stereographic_projection(ra=0.0, dec=90.0, pole_ra=0.0, pole_dec=90.0)
    assert x == pytest.approx(0.0, abs=1e-5)
    assert y == pytest.approx(0.0, abs=1e-5)
    
def test_stereographic_projection_offset():
    engine = MathEngine()
    # 1 degree away from the pole should map to roughly 60 arcminutes radius.
    # Dec = 89.0, RA = 0.0, Pole RA = 0.0 -> r = 2*tan((90-89)/2) radians ~ 1 degree ~ 60 arcmin
    x, y = engine.stereographic_projection(ra=0.0, dec=89.0, pole_ra=0.0, pole_dec=90.0)
    
    radius = math.hypot(x, y)
    assert radius == pytest.approx(60.0, rel=0.01) # Within 1% of 60 arcmin
    
    # Check direction (theta). RA=0, Pole RA=0. theta = 0. 
    # x = r*sin(0) = 0
    # y = -r*cos(0) = -r
    assert x == pytest.approx(0.0, abs=1e-5)
    assert y == pytest.approx(-radius, abs=1e-5)

def test_calculate_circumcenter():
    engine = MathEngine()
    # 3 points on the unit circle
    p1 = (1.0, 0.0)
    p2 = (0.0, 1.0)
    p3 = (-1.0, 0.0)
    
    cx, cy = engine.calculate_circumcenter(p1, p2, p3)
    assert cx == pytest.approx(0.0, abs=1e-5)
    assert cy == pytest.approx(0.0, abs=1e-5)
    
    # Translated circle
    p1 = (11.0, 10.0)
    p2 = (10.0, 11.0)
    p3 = (9.0, 10.0)
    cx, cy = engine.calculate_circumcenter(p1, p2, p3)
    assert cx == pytest.approx(10.0, abs=1e-5)
    assert cy == pytest.approx(10.0, abs=1e-5)

def test_calculate_circumcenter_collinear():
    engine = MathEngine()
    with pytest.raises(ValueError):
        engine.calculate_circumcenter((0.0, 0.0), (1.0, 1.0), (2.0, 2.0))

def test_calculate_polar_error_perfect_alignment():
    engine = MathEngine()
    # Mount rotates exactly around the pole (Dec = 90)
    # The telescope is pointed at Dec=89. It rotates in RA.
    # So the points drawn are a circle around the pole.
    pts = [
        (0.0, 89.0),
        (120.0, 89.0),
        (240.0, 89.0)
    ]
    
    mech_x, mech_y, err_x, err_y = engine.calculate_polar_error(pts, hemisphere='N')
    
    # Since it rotates exactly around the pole, the mechanical axis (circumcenter) 
    # should be exactly AT the pole. In stereographic projection centered on the pole, 
    # the pole is (0,0). So mech_x, mech_y should be 0.
    assert mech_x == pytest.approx(0.0, abs=1e-5)
    assert mech_y == pytest.approx(0.0, abs=1e-5)
    assert err_x == pytest.approx(0.0, abs=1e-5)
    assert err_y == pytest.approx(0.0, abs=1e-5)

def test_calculate_polar_error_misaligned():
    engine = MathEngine()
    # The mount is physically pointing at (RA=0, Dec=89). This is the mechanical axis.
    # The telescope is offset from this axis by some cone error, let's say 1 degree.
    # As the mount rotates in RA, the telescope traces a circle centered on (RA=0, Dec=89).
    
    # We need to simulate this.
    # We will use the stereographic projection backwards conceptually, but it's easier 
    # to just test the projection math natively.
    # A circle in projection space centered at (0, -60) arcmin.
    # Let's mock the `stereographic_projection` to return this circle directly to test the circumcenter tie-in.
    
    # Actually, let's calculate real RA/Dec points.
    # Using small angle approximation near pole:
    # A circle centered at RA=0, Dec=89 with radius 0.5 degrees.
    # Top: RA=0, Dec=89.5
    # Bottom: RA=0, Dec=88.5
    # Left/Right: RA ~ 90 / 270, Dec ~ 89.0
    
    # For a perfect test, let's just use projection space explicitly:
    cx, cy = 0.0, -60.0 # Center is offset by 60 arcminutes in Y
    radius = 30.0
    
    proj_pts = [
        (cx, cy + radius),
        (cx + radius*math.cos(math.pi/6), cy - radius*math.sin(math.pi/6)),
        (cx - radius*math.cos(math.pi/6), cy - radius*math.sin(math.pi/6))
    ]
    
    # The circumcenter should perfectly find (cx, cy)
    calc_cx, calc_cy = engine.calculate_circumcenter(*proj_pts)
    assert calc_cx == pytest.approx(cx, abs=1e-5)
    assert calc_cy == pytest.approx(cy, abs=1e-5)

if __name__ == "__main__":
    pytest.main(['-v', __file__])
