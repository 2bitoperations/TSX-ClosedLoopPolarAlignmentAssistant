import socket
import json
import logging
import subprocess
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from astropy.io import fits

logger = logging.getLogger(__name__)

# A solve that hasn't succeeded in this long won't succeed, so give up and
# let the caller take another frame.
PLATE_SOLVE_TIMEOUT_S = 15.0

# TSX's TCP server runs one script at a time and rejects the rest with these.
BUSY_MARKERS = ("Error = 219", "Another script is running", "Another socket command is still in progress")


def _sexagesimal(text: Optional[str]) -> Optional[float]:
    """Parses '+89 51 55.37' or '-11 29 18.83' into a float in the same unit."""
    if text is None:
        return None
    parts = str(text).strip().split()
    if not parts:
        return None
    try:
        sign = -1.0 if parts[0].startswith("-") else 1.0
        values = [abs(float(parts[0]))] + [float(p) for p in parts[1:3]]
    except ValueError:
        return None
    return sign * sum(v / 60.0 ** i for i, v in enumerate(values))


@dataclass(frozen=True)
class ExposureInfo:
    utc_mid: datetime  # Naive UTC at mid-exposure
    latitude_deg: float
    longitude_deg: float  # East positive
    elevation_m: float
    # Where the mount said it was pointing, from its own encoders and sync.
    # An unsynced mount at home reports Dec ~90 whatever the sky shows.
    mount_ra_hours: Optional[float] = None
    mount_dec_deg: Optional[float] = None
    mount_ha_hours: Optional[float] = None
    beyond_pole: Optional[bool] = None  # TSX's pier-side flag (FITS BTP)

    def describe_mount(self) -> str:
        if self.mount_dec_deg is None:
            return "mount position not in header"
        ra = f"{self.mount_ra_hours:.4f}h" if self.mount_ra_hours is not None else "?"
        ha = f"{self.mount_ha_hours:+.4f}h" if self.mount_ha_hours is not None else "?"
        btp = {None: "?", True: "1", False: "0"}[self.beyond_pole]
        return f"mount RA {ra}, Dec {self.mount_dec_deg:.4f}°, HA {ha}, BTP {btp}"


@dataclass(frozen=True)
class MountState:
    """The mount as TSX reports it: encoder/sync coordinates, not the plate solve."""
    ra_hours: float
    dec_deg: float
    # Everything below is None when the mount driver doesn't support it
    # (e.g. IsInLimit fails with Error = 206 on some drivers).
    az_deg: Optional[float] = None
    alt_deg: Optional[float] = None
    tracking: Optional[bool] = None
    ra_rate: Optional[float] = None  # TSX's offset from sidereal, arcsec/s; 0 means sidereal
    dec_rate: Optional[float] = None
    in_limit: Optional[bool] = None
    last_slew_error: Optional[int] = None

    def describe(self) -> str:
        def fmt(value, spec="", unit=""):
            if value is None:
                return "n/a"
            if isinstance(value, bool):
                return str(int(value))
            return f"{value:{spec}}{unit}"
        return (f"mount RA {self.ra_hours:.5f}h, Dec {self.dec_deg:.4f}°, Az {fmt(self.az_deg, '.3f', '°')}, "
                f"Alt {fmt(self.alt_deg, '.3f', '°')}, tracking {fmt(self.tracking)} "
                f"(rate offsets RA {fmt(self.ra_rate, '+.4f')}, Dec {fmt(self.dec_rate, '+.4f')}), "
                f"in limit {fmt(self.in_limit)}, last slew error {fmt(self.last_slew_error)}")


class TSXClient:
    def __init__(self, host: str, port: int = 3040, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        # Why the last _send_script returned None: "timeout", "busy", "refused", "error".
        self.last_failure: Optional[str] = None

    def _send_script(self, script: str, timeout_override: Optional[float] = None) -> Optional[str]:
        """Sends a JavaScript payload to the TSX TCP socket and returns the response."""
        self.last_failure = None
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
                if any(marker in response for marker in BUSY_MARKERS):
                    logger.warning(f"TSX is busy with an earlier command: {response}")
                    self.last_failure = "busy"
                    return None
                return response
        except socket.timeout:
            logger.error(f"Timeout while communicating with TSX at {self.host}:{self.port}. "
                         "If TSX's Script Debugger window is open, a script error stopped it; close it.")
            self.last_failure = "timeout"
            return None
        except ConnectionRefusedError:
            logger.error(f"Connection refused by TSX at {self.host}:{self.port}")
            self.last_failure = "refused"
            return None
        except Exception as e:
            logger.error(f"Unexpected error communicating with TSX: {e}")
            self.last_failure = "error"
            return None

    @property
    def is_stuck(self) -> bool:
        """True when TSX may still be running a command we gave up on."""
        return self.last_failure in ("timeout", "busy")

    def wait_until_idle(self, max_wait_s: float = 300.0, poll_s: float = 3.0, should_continue=None) -> bool:
        """
        Waits for TSX to finish whatever it is still running, such as a plate
        solve we stopped waiting for. TSX has no way to cancel an Image Link,
        and it rejects every other command until it finishes.
        """
        deadline = time.monotonic() + max_wait_s
        started = time.monotonic()
        while time.monotonic() < deadline:
            if should_continue is not None and not should_continue():
                return False
            response = self._send_script("Application.build;", timeout_override=poll_s + 2.0)
            if response is not None:
                logger.info(f"TSX is responding again after {time.monotonic() - started:.0f} s.")
                return True
            time.sleep(poll_s)
        logger.error(f"TSX still busy after {max_wait_s:.0f} s. It may need restarting.")
        return False

    def get_mount_state(self) -> Optional[MountState]:
        """Reads the mount's reported position, tracking and limit flags. Never connects the mount."""
        # Every call is guarded: an uncaught exception opens TSX's Script
        # Debugger, which blocks the TCP server until someone closes it.
        script = '''
var t = sky6RASCOMTele;
var o = {};
function opt(name, fn) {
    try { o[name] = fn(); }
    catch (e) { o[name] = null; o.missing = (o.missing || "") + name + ": " + e.message + "; "; }
}
try {
    o.connected = t.IsConnected;
    if (o.connected) {
        t.GetRaDec(); o.ra = t.dRa; o.dec = t.dDec;
        opt("az", function () { t.GetAzAlt(); o.alt = t.dAlt; return t.dAz; });
        opt("tracking", function () { return t.IsTracking; });
        opt("raRate", function () { return t.dRaTrackingRate; });
        opt("decRate", function () { return t.dDecTrackingRate; });
        opt("inLimit", function () { return t.IsInLimit; });
        opt("lastSlewError", function () { return t.LastSlewError; });
    }
} catch (e) {
    o.error = e.message;
}
JSON.stringify(o);
'''
        response = self._send_script(script)
        if not response:
            return None
        try:
            data = json.loads(response[response.find('{'):response.rfind('}') + 1])
            if data.get("error"):
                logger.error(f"TSX could not read the mount position: {data['error']}")
                return None
            if not data.get("connected"):
                logger.error("TSX reports the mount is not connected.")
                return None
            if data.get("missing"):
                logger.debug(f"Mount driver lacks some optional properties: {data['missing']}")

            def opt(key, cast):
                value = data.get(key)
                return None if value is None else cast(value)
            return MountState(float(data["ra"]), float(data["dec"]),
                              az_deg=opt("az", float), alt_deg=opt("alt", float),
                              tracking=opt("tracking", bool), ra_rate=opt("raRate", float),
                              dec_rate=opt("decRate", float), in_limit=opt("inLimit", bool),
                              last_slew_error=opt("lastSlewError", int))
        except (ValueError, KeyError, TypeError) as e:
            logger.error(f"Failed to parse mount state response {response!r}: {e}")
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
try {{
    cam.Asynchronous = 0;
    cam.AutoSaveOn = 1;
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
        """Commands TSX to plate solve a given FITS image and returns RA, Dec, Scale.

        Whether this uses All Sky Image Link is decided by the TSX checkbox
        Image Link > All Sky > "Use All Sky Image Link for scripted Image Link".
        The scripting API has no property for it (ImageLink only exposes
        pathToFITS, scale and unknownScale), so it can't be set from here.
        """
        fits_path_escaped = fits_path.replace('"', '\\"')
        scale_js = f"il.scale = {scale_hint};\n    il.unknownScale = 0;" if scale_hint else "il.unknownScale = 1;"
        script = f'''
var il = ImageLink;
try {{
    il.pathToFITS = "{fits_path_escaped}";
    {scale_js}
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
        response = self._send_script(script, timeout_override=PLATE_SOLVE_TIMEOUT_S)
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
                    logger.error(
                        f"TSX Plate Solve Error: {res_json.get('error')} "
                        "(check that Image Link > All Sky > 'Use All Sky Image Link "
                        "for scripted Image Link' is enabled in TSX)"
                    )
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
try {{
    tel.Connect();
    tel.Asynchronous = 0;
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
try {{
    tel.Connect();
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

    def get_focuser_position(self) -> Optional[float]:
        """The focuser position TSX reports, or None if no focuser is connected."""
        script = '''
var c = ccdsoftCamera;
try {
    var out = JSON.stringify(c.focIsConnected ? {"connected": 1, "position": c.focPosition} : {"connected": 0});
} catch (e) {
    var out = JSON.stringify({"connected": 0, "error": e.message});
}
out;
'''
        response = self._send_script(script)
        if not response:
            return None
        try:
            data = json.loads(response[response.find('{'):response.rfind('}') + 1])
        except ValueError:
            logger.error(f"Failed to parse focuser response: {response}")
            return None
        if data.get("error"):
            logger.error(f"TSX focuser query failed: {data['error']}")
            return None
        if not data.get("connected"):
            logger.error("TSX reports no focuser connected.")
            return None
        return float(data["position"])

    def move_focuser_to(self, target: int) -> Optional[float]:
        """Moves the focuser to an absolute position with TSX's relative In/Out moves; returns where it ended."""
        script = f'''
var c = ccdsoftCamera;
try {{
    var delta = {int(target)} - c.focPosition;
    if (delta > 0) c.focMoveOut(delta);
    if (delta < 0) c.focMoveIn(-delta);
    var out = JSON.stringify({{"success": true, "position": c.focPosition}});
}} catch (e) {{
    var out = JSON.stringify({{"success": false, "error": e.message}});
}}
out;
'''
        response = self._send_script(script, timeout_override=120.0)
        if not response:
            return None
        try:
            data = json.loads(response[response.find('{'):response.rfind('}') + 1])
        except ValueError:
            logger.error(f"Failed to parse focuser move response: {response}")
            return None
        if not data.get("success"):
            logger.error(f"TSX focuser move failed: {data.get('error')}")
            return None
        return float(data["position"])

    def get_exposure_info(self, fits_path: str) -> Optional[ExposureInfo]:
        """Reads when and where a frame was taken from its FITS header."""
        return self.read_exposure_info(self.fetch_file(fits_path))

    def read_exposure_info(self, local_path: str) -> Optional[ExposureInfo]:
        """Like get_exposure_info, for a frame already fetched with fetch_file."""
        try:
            header = fits.getheader(local_path)
            start = datetime.fromisoformat(header["DATE-OBS"])
            btp = header.get("BTP")
            return ExposureInfo(
                utc_mid=start + timedelta(seconds=float(header["EXPTIME"]) / 2.0),
                latitude_deg=float(header["OBSGEO-B"]),
                longitude_deg=float(header["OBSGEO-L"]),
                elevation_m=float(header["OBSGEO-H"]),
                mount_ra_hours=_sexagesimal(header.get("OBJCTRA")),
                mount_dec_deg=_sexagesimal(header.get("OBJCTDEC")),
                mount_ha_hours=_sexagesimal(header.get("TELEHA")),
                beyond_pole=None if btp is None else bool(int(btp)),
            )
        except (OSError, KeyError, ValueError) as e:
            logger.error(f"Failed to read FITS header of {local_path}: {e}")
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
