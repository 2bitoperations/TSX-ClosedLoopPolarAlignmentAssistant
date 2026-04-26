import math
from typing import Tuple, List

class MathEngine:
    def __init__(self):
        pass
        
    def _to_radians(self, deg: float) -> float:
        return deg * math.pi / 180.0
        
    def _to_degrees(self, rad: float) -> float:
        return rad * 180.0 / math.pi

    def stereographic_projection(self, ra: float, dec: float, pole_ra: float = 0.0, pole_dec: float = 90.0) -> Tuple[float, float]:
        """
        Projects RA/Dec (in degrees) to a 2D plane centered on the given pole.
        Returns x, y in arcminutes.
        """
        ra_rad = self._to_radians(ra)
        dec_rad = self._to_radians(dec)
        pole_ra_rad = self._to_radians(pole_ra)
        pole_dec_rad = self._to_radians(pole_dec)
        
        # Standard stereographic projection formulas
        # Assuming pole_dec is 90 for North Pole
        if pole_dec > 0:
            # North pole projection
            r = 2 * math.tan(math.pi/4 - dec_rad/2)
            theta = ra_rad - pole_ra_rad
        else:
            # South pole projection
            r = 2 * math.tan(math.pi/4 + dec_rad/2)
            theta = pole_ra_rad - ra_rad
            
        x = r * math.sin(theta)
        y = -r * math.cos(theta) # Y points towards Dec=90
        
        # Convert radians to arcminutes (approximate small angle)
        # 1 radian = 180*60/pi arcminutes ~ 3437.7 arcmin
        scale = 3437.74677
        return x * scale, y * scale

    def calculate_circumcenter(self, p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> Tuple[float, float]:
        """
        Calculates the circumcenter of three 2D points.
        Returns (cx, cy).
        """
        d = 2 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))
        if d == 0:
            raise ValueError("The points are collinear, cannot calculate circumcenter.")
            
        cx = ((p1[0]**2 + p1[1]**2) * (p2[1] - p3[1]) + (p2[0]**2 + p2[1]**2) * (p3[1] - p1[1]) + (p3[0]**2 + p3[1]**2) * (p1[1] - p2[1])) / d
        cy = ((p1[0]**2 + p1[1]**2) * (p3[0] - p2[0]) + (p2[0]**2 + p2[1]**2) * (p1[0] - p3[0]) + (p3[0]**2 + p3[1]**2) * (p2[0] - p1[0])) / d
        
        return cx, cy

    def calculate_polar_error(self, points: List[Tuple[float, float]], hemisphere: str = 'N') -> Tuple[float, float, float, float]:
        """
        Given 3 RA/Dec points (in degrees), calculates the center of rotation
        and the offset to the pole.
        Returns (mech_x, mech_y, error_az, error_alt) in arcminutes.
        Note: The mapping to Alt/Az relies on camera orientation or local hour angle.
        For now, this assumes a simplified projection where X ~ Az and Y ~ Alt 
        relative to the celestial pole on the projected plane.
        """
        if len(points) != 3:
            raise ValueError("Exactly 3 points are required to calculate the mechanical axis.")
            
        pole_dec = 90.0 if hemisphere == 'N' else -90.0
        # Use the first point's RA as the projection center RA to minimize distortion
        pole_ra = points[0][0]
        
        proj_points = [self.stereographic_projection(ra, dec, pole_ra, pole_dec) for ra, dec in points]
        
        # Calculate mechanical axis (center of rotation)
        mech_x, mech_y = self.calculate_circumcenter(proj_points[0], proj_points[1], proj_points[2])
        
        # The pole in this projection is at (0, 0)
        # So the vector from mechanical axis to pole is (0 - mech_x, 0 - mech_y)
        error_x = -mech_x
        error_y = -mech_y
        
        # We roughly map X to Azimuth error and Y to Altitude error.
        # A more rigorous transformation requires Local Sidereal Time and Latitude.
        # We will refine this if needed, but this provides a working 2D vector for the UI.
        return mech_x, mech_y, error_x, error_y

    def calculate_single_offset(self, ra: float, dec: float, target_x: float, target_y: float, hemisphere: str = 'N', pole_ra: float = 0.0) -> Tuple[float, float]:
        """
        For Phase 3: Project a single new solve and calculate distance to the target mechanical axis.
        """
        pole_dec = 90.0 if hemisphere == 'N' else -90.0
        x, y = self.stereographic_projection(ra, dec, pole_ra, pole_dec)
        
        # The error is how far the current point is from the target.
        err_x = target_x - x
        err_y = target_y - y
        
        return err_x, err_y
