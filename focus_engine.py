import numpy as np
import cv2
from numba import jit
from astropy.io import fits
import logging
import math

logger = logging.getLogger(__name__)

@jit(nopython=True)
def fast_centroid(image, x_start, x_end, y_start, y_end):
    sum_val = 0.0
    sum_x = 0.0
    sum_y = 0.0
    
    for y in range(y_start, y_end):
        for x in range(x_start, x_end):
            val = float(image[y, x])
            sum_val += val
            sum_x += val * x
            sum_y += val * y
            
    if sum_val == 0:
        return -1.0, -1.0
        
    return sum_x / sum_val, sum_y / sum_val

@jit(nopython=True)
def find_brightest_pixel(image):
    max_val = -1
    max_x = -1
    max_y = -1
    h, w = image.shape
    for y in range(h):
        for x in range(w):
            if image[y, x] > max_val:
                max_val = image[y, x]
                max_x = x
                max_y = y
    return max_x, max_y

def get_angle(x1, y1, x2, y2):
    """Returns angle in degrees [0, 180)."""
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    if angle < 0:
        angle += 180
    if angle >= 180:
        angle -= 180
    return angle

def fit_line_polar(segments):
    """
    Fits an infinite line to a set of segments. Returns (rho, theta) where theta is in radians.
    """
    if not segments:
        return None
    # Collect all points
    pts = []
    for x1, y1, x2, y2 in segments:
        pts.append([x1, y1])
        pts.append([x2, y2])
    pts = np.array(pts, dtype=np.float32)
    
    # Fit line using SVD (total least squares)
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    _, _, v = np.linalg.svd(centered)
    
    # direction vector
    dx, dy = v[0]
    
    # Line equation: x * (-dy) + y * (dx) = mean[0]*(-dy) + mean[1]*(dx)
    # This is equivalent to x * cos(theta) + y * sin(theta) = rho
    # Let normal vector be (-dy, dx)
    nx, ny = -dy, dx
    # Normalize normal vector
    norm = math.hypot(nx, ny)
    nx /= norm
    ny /= norm
    
    rho = mean[0]*nx + mean[1]*ny
    theta = math.atan2(ny, nx)
    
    if rho < 0:
        rho = -rho
        theta += math.pi
        
    if theta < 0:
        theta += 2*math.pi
    
    return rho, theta

def line_intersection(l1, l2):
    """Finds intersection of two polar lines (rho, theta). Returns (x,y) or None."""
    rho1, theta1 = l1
    rho2, theta2 = l2
    
    A = np.array([
        [np.cos(theta1), np.sin(theta1)],
        [np.cos(theta2), np.sin(theta2)]
    ])
    b = np.array([rho1, rho2])
    
    try:
        x, y = np.linalg.solve(A, b)
        return x, y
    except np.linalg.LinAlgError:
        return None

def point_line_distance(x, y, line):
    """Calculates perpendicular distance from point to polar line."""
    rho, theta = line
    return abs(x * math.cos(theta) + y * math.sin(theta) - rho)

def group_lines_by_angle(lines, tolerance=10.0):
    """Groups line segments into clusters based on their angle."""
    clusters = [] # list of dicts: {'mean_angle': a, 'segments': []}
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        a = get_angle(x1, y1, x2, y2)
        
        placed = False
        for c in clusters:
            # Check angle difference considering wrapping at 180
            diff = abs(c['mean_angle'] - a)
            diff = min(diff, 180 - diff)
            if diff < tolerance:
                c['segments'].append((x1, y1, x2, y2))
                # Update mean
                angles = [get_angle(*s) for s in c['segments']]
                # Care with wrapping mean
                s_sin = sum(math.sin(math.radians(2*ang)) for ang in angles)
                s_cos = sum(math.cos(math.radians(2*ang)) for ang in angles)
                mean_a = math.degrees(math.atan2(s_sin, s_cos) / 2.0)
                if mean_a < 0: mean_a += 180
                c['mean_angle'] = mean_a
                placed = True
                break
                
        if not placed:
            clusters.append({'mean_angle': a, 'segments': [(x1, y1, x2, y2)]})
            
    # Return clusters sorted by number of segments (descending)
    return sorted(clusters, key=lambda c: len(c['segments']), reverse=True)

class FocusEngine:
    def __init__(self):
        # We track previously seen tri-baht angles to assign sticky colors
        self.tri_bhat_state = [] # List of {'angle': float, 'color': str}

    def load_fits(self, filepath: str) -> np.ndarray:
        try:
            with fits.open(filepath) as hdul:
                data = hdul[0].data
                if data is None and len(hdul) > 1:
                    data = hdul[1].data
                return data.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to load FITS file {filepath}: {e}")
            return None

    def auto_subframe_coords(self, image: np.ndarray, box_size=400):
        h, w = image.shape
        # Blur the image to destroy single-pixel hot pixels and favor large, bright stars
        blurred = cv2.GaussianBlur(image, (11, 11), 0)
        px, py = find_brightest_pixel(blurred)
        
        half = 20
        y1, y2 = max(0, py - half), min(h, py + half)
        x1, x2 = max(0, px - half), min(w, px + half)
        cx, cy = fast_centroid(image, x1, x2, y1, y2)
        
        if cx == -1:
            cx, cy = px, py
            
        cx, cy = int(cx), int(cy)
        
        half_box = box_size // 2
        sx = max(0, cx - half_box)
        sy = max(0, cy - half_box)
        
        if sx + box_size > w: sx = max(0, w - box_size)
        if sy + box_size > h: sy = max(0, h - box_size)
        
        return sx, sy, min(box_size, w), min(box_size, h)

    def calculate_fwhm(self, image: np.ndarray):
        h, w = image.shape
        px, py = find_brightest_pixel(image)
        
        half = 30
        y1, y2 = max(0, py - half), min(h, py + half)
        x1, x2 = max(0, px - half), min(w, px + half)
        cx, cy = fast_centroid(image, x1, x2, y1, y2)
        
        if cx == -1:
            return 0.0, []
            
        var_x = 0.0
        var_y = 0.0
        sum_val = 0.0
        
        for y in range(int(y1), int(y2)):
            for x in range(int(x1), int(x2)):
                val = image[y, x]
                var_x += val * (x - cx)**2
                var_y += val * (y - cy)**2
                sum_val += val
                
        if sum_val == 0: return 0.0, []
        
        sig_x = np.sqrt(var_x / sum_val)
        sig_y = np.sqrt(var_y / sum_val)
        
        fwhm_x = 2.355 * sig_x
        fwhm_y = 2.355 * sig_y
        fwhm = (fwhm_x + fwhm_y) / 2.0
        
        overlay = [(cx, cy, max(fwhm_x, fwhm_y))]
        
        return fwhm, overlay

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        img_min = np.min(image)
        img_max = np.max(image)
        if img_max == img_min:
            return np.zeros(image.shape, dtype=np.uint8)
            
        # Use a non-linear log stretch to pull up faint diffraction spikes
        f_img = image - img_min
        log_img = np.log1p(f_img)
        norm = (log_img / np.log1p(img_max - img_min)) * 255.0
        return norm.astype(np.uint8)

    def calculate_bahtinov(self, image: np.ndarray):
        norm = self._normalize_image(image)
        # Blur slightly to reduce noise
        blurred = cv2.GaussianBlur(norm, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, minLineLength=30, maxLineGap=15)
        
        if lines is None or len(lines) < 3:
            return 0.0, []
            
        clusters = group_lines_by_angle(lines, tolerance=12.0)
        
        # Need at least 3 prominent angles for Bahtinov (central, X-left, X-right)
        if len(clusters) < 3:
            return 0.0, []
            
        # Top 3 clusters by segment count
        top_clusters = clusters[:3]
        
        # Sort these 3 clusters by their angles to identify the central vs angled ones.
        # Actually, the angle differences between the 3 should be roughly 20-30 degrees.
        # Let's sort them by angle
        top_clusters.sort(key=lambda x: x['mean_angle'])
        
        # The central line is typically exactly between the other two.
        # Calculate differences:
        diff_0_1 = min(abs(top_clusters[1]['mean_angle'] - top_clusters[0]['mean_angle']), 180 - abs(top_clusters[1]['mean_angle'] - top_clusters[0]['mean_angle']))
        diff_1_2 = min(abs(top_clusters[2]['mean_angle'] - top_clusters[1]['mean_angle']), 180 - abs(top_clusters[2]['mean_angle'] - top_clusters[1]['mean_angle']))
        diff_2_0 = min(abs(top_clusters[0]['mean_angle'] - top_clusters[2]['mean_angle']), 180 - abs(top_clusters[0]['mean_angle'] - top_clusters[2]['mean_angle']))
        
        # The two lines with the largest difference are the outer X lines, the one left over is central.
        diffs = [(diff_0_1, 2), (diff_1_2, 0), (diff_2_0, 1)] # (diff, index of opposite/central)
        diffs.sort(reverse=True)
        central_idx = diffs[0][1]
        
        outer_indices = [i for i in range(3) if i != central_idx]
        
        line_central = fit_line_polar(top_clusters[central_idx]['segments'])
        line_a = fit_line_polar(top_clusters[outer_indices[0]]['segments'])
        line_b = fit_line_polar(top_clusters[outer_indices[1]]['segments'])
        
        if not line_central or not line_a or not line_b:
            return 0.0, []
            
        inter = line_intersection(line_a, line_b)
        if not inter:
            return 0.0, []
            
        ix, iy = inter
        error = point_line_distance(ix, iy, line_central)
        
        # Prepare overlay
        overlay = []
        
        # We will draw the infinite lines limited to the image bounds for visualization
        h, w = image.shape
        def get_endpoints(rho, theta):
            # find intersections with image borders
            pts = []
            if abs(np.sin(theta)) > 1e-5:
                y0 = rho / np.sin(theta)
                yw = (rho - w * np.cos(theta)) / np.sin(theta)
                if 0 <= y0 <= h: pts.append((0, y0))
                if 0 <= yw <= h: pts.append((w, yw))
            if abs(np.cos(theta)) > 1e-5:
                x0 = rho / np.cos(theta)
                xh = (rho - h * np.sin(theta)) / np.cos(theta)
                if 0 <= x0 <= w: pts.append((x0, 0))
                if 0 <= xh <= w: pts.append((xh, h))
            if len(pts) >= 2:
                return pts[0], pts[1]
            return (0,0), (0,0)
            
        p1, p2 = get_endpoints(*line_central)
        overlay.append({'x1': p1[0], 'y1': p1[1], 'x2': p2[0], 'y2': p2[1], 'color': 'y'})
        
        p1, p2 = get_endpoints(*line_a)
        overlay.append({'x1': p1[0], 'y1': p1[1], 'x2': p2[0], 'y2': p2[1], 'color': 'r'})
        
        p1, p2 = get_endpoints(*line_b)
        overlay.append({'x1': p1[0], 'y1': p1[1], 'x2': p2[0], 'y2': p2[1], 'color': 'r'})
        
        # Add a small circle at the intersection
        overlay.append((ix, iy, 5.0))
        
        return error, overlay

    def calculate_tri_bahtinov(self, image: np.ndarray):
        norm = self._normalize_image(image)
        blurred = cv2.GaussianBlur(norm, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=20, maxLineGap=10)
        
        if lines is None or len(lines) < 9:
            return 0.0, [0.0, 0.0, 0.0], []
            
        clusters = group_lines_by_angle(lines, tolerance=8.0)
        
        # We need at least 9 distinct prominent angles
        if len(clusters) < 9:
            return 0.0, [0.0, 0.0, 0.0], []
            
        top_clusters = clusters[:9]
        top_clusters.sort(key=lambda x: x['mean_angle'])
        
        # Tri-Bahtinov has 3 sets of 3 lines.
        # Within each set, lines are ~20 degrees apart.
        # Between sets, the central lines are 60 degrees apart.
        # Because we sorted by angle, we can greedily group them into 3 sets of 3.
        # A safer approach is to find the 3 "central" spikes which are spaced by ~60 degrees.
        
        # Simple grouping: assume sorted list has 3 contiguous groups of 3
        # E.g. [10, 30, 50] (Set 1), [70, 90, 110] (Set 2), [130, 150, 170] (Set 3)
        # This works if all 9 were perfectly detected.
        # Let's try to identify sets dynamically based on the 60 degree separation of central spikes.
        
        # Find 3 clusters that are roughly 60 degrees apart to act as central lines.
        centers = []
        for i in range(len(top_clusters)):
            for j in range(i+1, len(top_clusters)):
                for k in range(j+1, len(top_clusters)):
                    a1 = top_clusters[i]['mean_angle']
                    a2 = top_clusters[j]['mean_angle']
                    a3 = top_clusters[k]['mean_angle']
                    
                    # Check if diffs are ~60 deg
                    d1 = min(abs(a1-a2), 180-abs(a1-a2))
                    d2 = min(abs(a2-a3), 180-abs(a2-a3))
                    d3 = min(abs(a3-a1), 180-abs(a3-a1))
                    
                    if 50 < d1 < 70 and 50 < d2 < 70 and 50 < d3 < 70:
                        centers = [(i, a1), (j, a2), (k, a3)]
                        break
                if centers: break
            if centers: break
            
        if not centers:
            # Fallback simple split if 60deg search failed
            sets = [top_clusters[0:3], top_clusters[3:6], top_clusters[6:9]]
        else:
            # We found the 3 central lines. Now find the two closest lines to each center to form its X.
            sets = []
            used = set([centers[0][0], centers[1][0], centers[2][0]])
            for c_idx, c_ang in centers:
                current_set = [top_clusters[c_idx]]
                # Find two unused clusters with angles closest to c_ang +- 20
                distances = []
                for idx, cl in enumerate(top_clusters):
                    if idx in used: continue
                    a = cl['mean_angle']
                    diff = min(abs(a-c_ang), 180-abs(a-c_ang))
                    distances.append((diff, idx))
                distances.sort()
                # Take top 2 closest
                if len(distances) >= 2:
                    current_set.append(top_clusters[distances[0][1]])
                    current_set.append(top_clusters[distances[1][1]])
                    used.add(distances[0][1])
                    used.add(distances[1][1])
                sets.append(current_set)

        # Process each set
        h, w = image.shape
        def get_endpoints(rho, theta):
            pts = []
            if abs(np.sin(theta)) > 1e-5:
                y0 = rho / np.sin(theta)
                yw = (rho - w * np.cos(theta)) / np.sin(theta)
                if 0 <= y0 <= h: pts.append((0, y0))
                if 0 <= yw <= h: pts.append((w, yw))
            if abs(np.cos(theta)) > 1e-5:
                x0 = rho / np.cos(theta)
                xh = (rho - h * np.sin(theta)) / np.cos(theta)
                if 0 <= x0 <= w: pts.append((x0, 0))
                if 0 <= xh <= w: pts.append((xh, h))
            if len(pts) >= 2:
                return pts[0], pts[1]
            return (0,0), (0,0)

        spike_errs = []
        overlay = []
        
        # Determine sticky colors based on central angle
        # Sets contain 3 clusters. The first one is the "central" if we used the 60deg logic,
        # otherwise we approximate it.
        analyzed_sets = []
        for s in sets:
            if len(s) < 3: continue
            
            # Identify central line within the set (the one in the middle angle-wise)
            s.sort(key=lambda x: x['mean_angle'])
            # Since wrap-around can happen, checking differences is safer
            diffs = [
                (min(abs(s[1]['mean_angle'] - s[0]['mean_angle']), 180-abs(s[1]['mean_angle'] - s[0]['mean_angle'])), 2),
                (min(abs(s[2]['mean_angle'] - s[1]['mean_angle']), 180-abs(s[2]['mean_angle'] - s[1]['mean_angle'])), 0),
                (min(abs(s[0]['mean_angle'] - s[2]['mean_angle']), 180-abs(s[0]['mean_angle'] - s[2]['mean_angle'])), 1)
            ]
            diffs.sort(reverse=True)
            c_idx = diffs[0][1]
            
            outer = [i for i in range(3) if i != c_idx]
            
            c_angle = s[c_idx]['mean_angle']
            analyzed_sets.append({
                'c_angle': c_angle,
                'c_cluster': s[c_idx],
                'a_cluster': s[outer[0]],
                'b_cluster': s[outer[1]]
            })

        if len(analyzed_sets) != 3:
            return 0.0, [0.0, 0.0, 0.0], []

        # Sticky colors logic
        # We have 3 target colors: 'r', 'g', 'b'
        target_colors = ['r', 'g', 'b']
        if not self.tri_bhat_state:
            # Initial state: sort by angle and assign r, g, b
            analyzed_sets.sort(key=lambda x: x['c_angle'])
            for i in range(3):
                self.tri_bhat_state.append({'angle': analyzed_sets[i]['c_angle'], 'color': target_colors[i]})
                analyzed_sets[i]['color'] = target_colors[i]
        else:
            # Match current sets to previous state to maintain color
            used_colors = set()
            for aset in analyzed_sets:
                # Find closest historical angle
                best_match = None
                min_diff = 180
                for state in self.tri_bhat_state:
                    if state['color'] in used_colors: continue
                    diff = min(abs(aset['c_angle'] - state['angle']), 180 - abs(aset['c_angle'] - state['angle']))
                    if diff < min_diff:
                        min_diff = diff
                        best_match = state
                if best_match and min_diff < 30: # 30 degree tolerance for rotation tracking
                    aset['color'] = best_match['color']
                    used_colors.add(best_match['color'])
                    best_match['angle'] = aset['c_angle'] # Update state
                else:
                    # Fallback if lost tracking
                    avail = list(set(target_colors) - used_colors)
                    if avail:
                        aset['color'] = avail[0]
                        used_colors.add(avail[0])
                        # update state blindly
                        for state in self.tri_bhat_state:
                            if state['color'] == aset['color']:
                                state['angle'] = aset['c_angle']

        for aset in analyzed_sets:
            l_c = fit_line_polar(aset['c_cluster']['segments'])
            l_a = fit_line_polar(aset['a_cluster']['segments'])
            l_b = fit_line_polar(aset['b_cluster']['segments'])
            
            if not l_c or not l_a or not l_b:
                spike_errs.append(0.0)
                continue
                
            inter = line_intersection(l_a, l_b)
            if not inter:
                spike_errs.append(0.0)
                continue
                
            ix, iy = inter
            err = point_line_distance(ix, iy, l_c)
            spike_errs.append(err)
            
            color = aset.get('color', 'y')
            
            p1, p2 = get_endpoints(*l_c)
            overlay.append({'x1': p1[0], 'y1': p1[1], 'x2': p2[0], 'y2': p2[1], 'color': color})
            
            p1, p2 = get_endpoints(*l_a)
            overlay.append({'x1': p1[0], 'y1': p1[1], 'x2': p2[0], 'y2': p2[1], 'color': color})
            
            p1, p2 = get_endpoints(*l_b)
            overlay.append({'x1': p1[0], 'y1': p1[1], 'x2': p2[0], 'y2': p2[1], 'color': color})
            
            overlay.append((ix, iy, 5.0)) # Intersection point
            
        total_err = sum(spike_errs) / max(1, len([e for e in spike_errs if e > 0]))
        
        # Ensure we return exactly 3 errors for the UI graph
        while len(spike_errs) < 3: spike_errs.append(0.0)
        
        # Sort spike errors to ensure they plot consistently based on color?
        # The main window expects [spike1, spike2, spike3] to be mapped to R, G, B lines.
        # Let's map the errors to the exact index so Spike 1 is always Red, Spike 2 Green, Spike 3 Blue.
        ordered_errs = [0.0, 0.0, 0.0]
        color_to_idx = {'r': 0, 'g': 1, 'b': 2}
        for aset, err in zip(analyzed_sets, spike_errs):
            if 'color' in aset and aset['color'] in color_to_idx:
                ordered_errs[color_to_idx[aset['color']]] = err
                
        return total_err, ordered_errs, overlay
