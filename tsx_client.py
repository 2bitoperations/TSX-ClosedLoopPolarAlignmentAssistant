import socket
import json
import logging
import subprocess
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from astropy.io import fits

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ExposureInfo:
    utc_mid: datetime  # Naive UTC at mid-exposure
    latitude_deg: float
    longitude_deg: float  # East positive
    elevation_m: float

class TSXClient:
    def __init__(self, host: str, port: int = 3040, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = timeout

    def _send_script(self, script: str, timeout_override: Optional[float] = None) -> Optional[str]:
        """Sends a JavaScript payload to the TSX TCP socket and returns the response."""
        try:
            conn_timeout = timeout_override if timeout_override is not None else self.timeout
            with socket.create_connection((self.host, self.port), timeout=conn_timeout) as s:

                # TSX expects the script. We might need a newline terminator depending on TSX version,
                # but usually the script block is sent followed by \r\n
                payload = f"/* Java Script */\n{script}\n"
                
                s.sendall(payload.encode('utf-8'))
                
                # Receive the response. TSX sends back the result of the evaluation.
                # A robust implementation might need to read until a terminator, 
                # but for now we read a large chunk.
                response_bytes = s.recv(4096)
                
                # TSX sometimes prefixes responses or separates errors with "|"
                # We decode and strip trailing whitespace/newlines
                response = response_bytes.decode('utf-8').strip()
                return response
        except socket.timeout:
            logger.error(f"Timeout while communicating with TSX at {self.host}:{self.port}")
            return None
        except ConnectionRefusedError:
            logger.error(f"Connection refused by TSX at {self.host}:{self.port}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error communicating with TSX: {e}")
            return None

    def verify_connection(self) -> bool:
        """Verifies connection by requesting the TSX version."""
        script = '''
var out = "Connected: TSX Version " + Application.version;
out;
'''
        response = self._send_script(script)
        if response and "Connected" in response:
            logger.info(f"Successfully verified TSX connection: {response}")
            return True
        logger.warning(f"Failed to verify TSX connection. Response: {response}")
        return False

    def capture_image(self) -> Optional[str]:
        """Commands TSX to take an image using current TSX GUI settings and returns the saved file path."""
        script = f'''
var cam = ccdsoftCamera;
cam.Asynchronous = 0;
cam.AutoSaveOn = 1;
try {{
    cam.TakeImage();
    var out = JSON.stringify({{"success": true, "path": cam.LastImageFileName}});
}} catch (e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script, timeout_override=120.0)
        if not response:
            return None
        
        # Strip potential TSX prefix if any (sometimes it outputs "No error. | {json}")
        # We try to extract JSON.
        try:
            # simple attempt to find json
            start_idx = response.find('{')
            end_idx = response.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                res_json = json.loads(response[start_idx:end_idx+1])
                if res_json.get("success"):
                    return res_json.get("path")
                else:
                    logger.error(f"TSX Capture Error: {res_json.get('error')}")
                    return None
        except json.JSONDecodeError:
            pass
            
        logger.error(f"Failed to parse capture response: {response}")
        return None

    def set_subframe(self, x: int, y: int, width: int, height: int) -> bool:
        """Sets a subframe for subsequent captures."""
        script = f'''
var cam = ccdsoftCamera;
try {{
    var bx = cam.BinX;
    var by = cam.BinY;
    cam.Subframe = 1;
    cam.SubframeLeft = {x} * bx;
    cam.SubframeTop = {y} * by;
    cam.SubframeRight = ({x} + {width}) * bx;
    cam.SubframeBottom = ({y} + {height}) * by;
    var out = JSON.stringify({{"success": true}});
}} catch (e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script)
        if not response:
            return False
        if '"success": true' in response or '"success":true' in response:
            return True
        logger.error(f"Failed to set subframe: {response}")
        return False

    def clear_subframe(self) -> bool:
        """Clears any active subframe for full frame captures."""
        script = '''
var cam = ccdsoftCamera;
try {
    cam.Subframe = 0;
    var out = JSON.stringify({"success": true});
} catch (e) {
    var out = JSON.stringify({"success": false, "error": e.message});
}
out;
'''
        response = self._send_script(script)
        if not response:
            return False
        if '"success": true' in response or '"success":true' in response:
            return True
        logger.error(f"Failed to clear subframe: {response}")
        return False

    def plate_solve(self, fits_path: str, scale_hint: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Commands TSX to plate solve a given FITS image and returns RA, Dec, Scale."""
        fits_path_escaped = fits_path.replace('"', '\\"')
        scale_js = f"il.scale = {scale_hint};\n    il.unknownScale = 0;" if scale_hint else "il.unknownScale = 1;"
        script = f'''
var il = ImageLink;
il.pathToFITS = "{fits_path_escaped}";
{scale_js}
try {{
    il.execute();
    var res = ImageLinkResults;
    if (res.succeeded) {{
        var out = JSON.stringify({{"success": true, "ra": res.imageCenterRAJ2000, "dec": res.imageCenterDecJ2000, "scale": res.imageScale}});
    }} else {{
        var out = JSON.stringify({{"success": false, "error": res.errorText}});
    }}
}} catch(e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script, timeout_override=120.0)
        if not response:
            return None
            
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                res_json = json.loads(response[start_idx:end_idx+1])
                if res_json.get("success"):
                    return {"ra": res_json.get("ra"), "dec": res_json.get("dec"), "scale": res_json.get("scale")}
                else:
                    logger.error(f"TSX Plate Solve Error: {res_json.get('error')}")
                    return None
        except json.JSONDecodeError:
            pass

        logger.error(f"Failed to parse plate solve response: {response}")
        return None

    def jog_ra(self, arcmin: float) -> bool:
        """
        Jogs the mount in RA. Positive is East. TSX takes an on-sky distance in
        arcminutes, so the RA axis rotates by arcmin / cos(dec).
        """
        amount = abs(arcmin)
        direction = "East" if arcmin > 0 else "West"

        script = f'''
var tel = sky6RASCOMTele;
tel.Connect();
tel.Asynchronous = 0;
try {{
    tel.Jog({amount}, "{direction}");
    var out = JSON.stringify({{"success": true}});
}} catch(e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script, timeout_override=120.0)
        if not response:
            return False
            
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                res_json = json.loads(response[start_idx:end_idx+1])
                if res_json.get("success"):
                    return True
                else:
                    logger.error(f"TSX Slew Error: {res_json.get('error')}")
                    return False
        except json.JSONDecodeError:
            pass

        logger.error(f"Failed to parse slew response: {response}")
        return False

    def set_tracking(self, enable: bool) -> bool:
        """Enables or disables mount tracking."""
        track_val = 1 if enable else 0
        script = f'''
var tel = sky6RASCOMTele;
tel.Connect();
try {{
    tel.SetTracking({track_val}, 1, 0.0, 0.0);
    var out = JSON.stringify({{"success": true}});
}} catch(e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script)
        if not response:
            return False
            
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                res_json = json.loads(response[start_idx:end_idx+1])
                if res_json.get("success"):
                    logger.info(f"TSX tracking set to {enable}")
                    return True
                else:
                    logger.error(f"TSX Tracking Error: {res_json.get('error')}")
                    return False
        except json.JSONDecodeError:
            pass

        logger.error(f"Failed to parse tracking response: {response}")
        return False

    def get_exposure_info(self, fits_path: str) -> Optional[ExposureInfo]:
        """Reads when and where a frame was taken from its FITS header."""
        try:
            header = fits.getheader(self.fetch_file(fits_path))
            start = datetime.fromisoformat(header["DATE-OBS"])
            return ExposureInfo(
                utc_mid=start + timedelta(seconds=float(header["EXPTIME"]) / 2.0),
                latitude_deg=float(header["OBSGEO-B"]),
                longitude_deg=float(header["OBSGEO-L"]),
                elevation_m=float(header["OBSGEO-H"]),
            )
        except (OSError, KeyError, ValueError) as e:
            logger.error(f"Failed to read FITS header of {fits_path}: {e}")
            return None

    def fetch_file(self, remote_path: str) -> str:
        """Fetches a remote file via SCP if TSX is running on another machine."""
        if self.host in ['localhost', '127.0.0.1', '::1']:
            return remote_path
            
        local_path = f"/tmp/{os.path.basename(remote_path)}"
        try:
            logger.debug(f"Fetching remote file: {remote_path} to {local_path}")
            # Revert SCP quoting: bare string works correctly due to subprocess array handling
            subprocess.run(["scp", f"{self.host}:{remote_path}", local_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return local_path
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to fetch remote FITS file via SCP: {e}")
            return remote_path # Fallback
