import socket
import json
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class TSXClient:
    def __init__(self, host: str, port: int = 3040, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = timeout

    def _send_script(self, script: str) -> Optional[str]:
        """Sends a JavaScript payload to the TSX TCP socket and returns the response."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(self.timeout)
                s.connect((self.host, self.port))
                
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
var app = new Application();
var version = app.version;
var out = "Connected: TSX Version " + version;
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
var cam = new ccdsoftCamera();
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
        response = self._send_script(script)
        if not response:
            return None
        
        # Strip potential TSX prefix if any (sometimes it outputs "No error. | {json}")
        # We try to extract JSON.
        try:
            # simple attempt to find json
            start_idx = response.find('{')
            if start_idx != -1:
                res_json = json.loads(response[start_idx:])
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
var cam = new ccdsoftCamera();
try {{
    cam.Subframe = 1;
    cam.SubframeLeft = {x};
    cam.SubframeTop = {y};
    cam.SubframeRight = {x + width};
    cam.SubframeBottom = {y + height};
    var out = JSON.stringify({{"success": true}});
}} catch (e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script)
        if not response:
            return False
        if '"success": true' in response:
            return True
        logger.error(f"Failed to set subframe: {response}")
        return False

    def clear_subframe(self) -> bool:
        """Clears any active subframe for full frame captures."""
        script = '''
var cam = new ccdsoftCamera();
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
        if '"success": true' in response:
            return True
        logger.error(f"Failed to clear subframe: {response}")
        return False

    def plate_solve(self, fits_path: str) -> Optional[Dict[str, Any]]:
        """Commands TSX to plate solve a given FITS image and returns RA, Dec, Scale."""
        fits_path_escaped = fits_path.replace('"', '\\"')
        script = f'''
var il = new ImageLink();
il.pathToFITS = "{fits_path_escaped}";
il.unknownScale = 1;
try {{
    il.Execute();
    var out = JSON.stringify({{"success": true, "ra": il.centerRightAscension, "dec": il.centerDeclination, "scale": il.imageScale}});
}} catch(e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script)
        if not response:
            return None
            
        try:
            start_idx = response.find('{')
            if start_idx != -1:
                res_json = json.loads(response[start_idx:])
                if res_json.get("success"):
                    return {"ra": res_json.get("ra"), "dec": res_json.get("dec"), "scale": res_json.get("scale")}
                else:
                    logger.error(f"TSX Plate Solve Error: {res_json.get('error')}")
                    return None
        except json.JSONDecodeError:
            pass

        logger.error(f"Failed to parse plate solve response: {response}")
        return None

    def slew_ra(self, ra_offset_hours: float) -> bool:
        """Commands TSX to slew the mount relative to its current RA."""
        # 1. Get current RA
        # 2. Add offset
        # 3. Slew
        script = f'''
var tel = new sky6RASCOMTele();
tel.Connect();
tel.GetRaDec();
var newRa = tel.dRa + {ra_offset_hours};
var dec = tel.dDec;
tel.Asynchronous = 0;
try {{
    tel.SlewToRaDec(newRa, dec, "TSX-CLPA Slew");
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
            if start_idx != -1:
                res_json = json.loads(response[start_idx:])
                if res_json.get("success"):
                    return True
                else:
                    logger.error(f"TSX Slew Error: {res_json.get('error')}")
                    return False
        except json.JSONDecodeError:
            pass

        logger.error(f"Failed to parse slew response: {response}")
        return False
