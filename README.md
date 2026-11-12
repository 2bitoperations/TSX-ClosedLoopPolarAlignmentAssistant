# TSX Closed-Loop Polar Alignment Assistant (TSX-CLPA)

A Python-based desktop utility that interfaces with Software Bisque's TheSkyX (TSX) to orchestrate a closed-loop polar alignment routine. 

This tool replicates the ASIAIR polar alignment user experience for non-Paramount mounts, but elevates it by optionally providing exact "turn the screw X times" instructions based on a one-time mechanical calibration.

## Philosophy: Native TSX Settings
This application honors the current TSX GUI settings. **You must set your camera exposure settings, gain, binning, filters, and subframe geometry directly in TheSkyX** before starting an alignment. 
When TSX-CLPA triggers a capture, it simply tells TSX to "take an image" using whatever settings you have active. The application will not override them.

## Features
- **Phase 0 Calibration:** Measure and save your mount's mechanical displacement per screw turn.
- **Closed-Loop Feedback:** Get real-time, actionable adjustments ("Raise 0° 12' 30 (Turn altitude screw 1.5 turns)").
- **Rolling Error Graph:** Visually track convergence of altitude and azimuth errors over a 5-10 minute rolling window.
- **Tracking-Safe Measurement:** Works in an Earth-fixed frame using each frame's exposure time, so drift from a misaligned mount does not bias the result.
- **Fault Tolerant:** Automatically recovers from temporary plate solve failures (like passing clouds or tree branches) without crashing.

## Requirements
- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (for dependency management)
- TheSkyX Professional with TCP Server enabled (default port 3040)

## Installation & Usage

1. **Install dependencies and launch the app via `uv`:**
   ```bash
   uv sync
   uv run main.py
   ```

2. **Connect to TSX:**
   - Ensure the TCP Server is listening in TSX (`Tools` -> `TCP Server` -> `Listening` checked, port 3040).
   - If no IP is specified, the app will prompt you for the IP address and validate the connection before starting.
   - Alternatively, pass the IP via CLI:
     ```bash
     uv run main.py --ip 192.168.1.100
     ```

## Workflow
1. Run the **Calibration Wizard** (optional, but required for "screw turn" metrics).
2. Configure your camera in TSX to take an appropriate image (e.g., 2-second exposure, correct filter, binned if necessary) that easily plate solves.
3. Point away from the pole, below Dec 85°, with room for the RA sweep. North of the zenith works well; avoid due East, due West, and overhead, where altitude and azimuth adjustments look alike.
4. Set **RA Sweep** (default 30°, 10-90°). This is the total RA axis rotation across the three points. Wider sweeps are more accurate.
5. Click **Start Alignment**. The app takes one frame before moving, to confirm that capture and plate solving work.
6. Follow the live instructions to zero out your Altitude and Azimuth errors! Azimuth is shown as the rotation of the mount itself, which is larger than the on-sky error by 1/cos(latitude).

The site's latitude, longitude, and elevation come from each frame's FITS header, so keep them correct in TSX. The log records the on-sky values for comparison with TPoint.

## Testing
`uv run pytest` is safe to run. `test_tsx_client_live.py` slews a real mount, so it only runs with `TSX_LIVE_TESTS=1` set.
