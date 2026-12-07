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

3. **Install ASTAP (strongly recommended).** See [Plate solving with ASTAP](#plate-solving-with-astap) below. Without it, the app falls back to TSX Image Link.

4. **If you use TSX Image Link instead, turn on All Sky Image Link for scripts (one-time, in TSX):**
   - Open `Tools` -> `Image Link`, go to the **All Sky** tab, and check **Use All Sky Image Link for scripted Image Link**. The All Sky database must be downloaded (same tab).
   - TSX has no script call for this setting (checked on build 14036), so the app can't turn it on for you. TSX saves it, so you only set it once.
   - Without it, scripted solves use the regular Image Link, which needs a good scale and catalog coverage and fails far more often in a blind search.

## Plate solving with ASTAP

[ASTAP](https://www.hnsky.org/astap.htm) is a free plate solver. It runs on the computer running this app, which fetches each frame from TSX anyway. The app uses ASTAP whenever it finds both the program and a star database. The **Plate solver** line under the toolbar tells you which solver is active.

ASTAP is better than TSX Image Link for this job:
- **TSX can't be stopped.** It can hang on a shaky frame for minutes, and it rejects every other command until it finishes. Each ASTAP solve is a separate process, killed after 15 s.
- **Phase 3 solves are fast.** They're hinted with the last solved position, and fall back to a blind solve if the hint misses.
- **Blind solves ignore the mount's RA/Dec.** The FITS header holds the position the mount reports, which is wrong on an unsynced mount (about 10° off on 2026-11-28), so it isn't used as a hint.

### Which star database

You need one database that matches your field of view. Use the **image height** in degrees: arcsec/px × height in pixels ÷ 3600. The 2026-11-28 frames were 0.9° × 0.6° (2.1″/px, 1562 × 1044 px, 4×4 binned).

| Database | Field of view | Download size |
|---|---|---|
| **D50** (recommended) | 0.2° to 6° | 936 MB (.pkg) / 867 MB (.deb) |
| D20 (smaller) | 0.3° to 6° | 435 MB / 393 MB |
| D80 (tiny fields) | 0.15° to 6° | 1.3 GB |

All files are at <https://sourceforge.net/projects/astap-program/files/>: `macOS installer/`, `linux_installer/` and `star_databases/`.

### macOS (Apple silicon or Intel)

1. **The program.** Download `astap_command-line_version_macOS_M1.zip`, or `..._macOS_x86_64.zip` on an Intel Mac, from `macOS installer/`. Then, in Terminal:
   ```bash
   cd ~/Downloads
   unzip astap_command-line_version_macOS_M1.zip      # gives astap_cli
   sudo mkdir -p /usr/local/bin
   sudo mv astap_cli /usr/local/bin/
   sudo xattr -d com.apple.quarantine /usr/local/bin/astap_cli 2>/dev/null   # browser downloads are quarantined
   sudo codesign --force -s - /usr/local/bin/astap_cli   # required on Apple silicon, once
   astap_cli -h | head -3                                # should print ASTAP's help, not "killed"
   ```
   If you'd rather have the GUI app, install `astap_M1.pkg` (or `astap.pkg` on Intel) instead, then run `codesign --force -s - /Applications/ASTAP.app/Contents/MacOS/astap` once. The app finds either one.
2. **The star database.** Download `d50_star_database.pkg` from `star_databases/` and open it. It installs into `/usr/local/opt/astap`, where the app looks automatically. On macOS 15.1 and later, the right-click → Open trick no longer gets past Gatekeeper. Either allow the installer under **System Settings → Privacy & Security** (scroll to the bottom), or run `xattr -cr ~/Downloads/d50_star_database.pkg` first.

   **Without admin rights**, unpack the database anywhere instead:
   ```bash
   pkgutil --expand-full ~/Downloads/d50_star_database.pkg ~/astap-d50
   find ~/astap-d50 -name '*.1476' | head -1    # e.g. ~/astap-d50/d50.pkg/Payload/d50_1527.1476
   ```
   Then click **Set ASTAP Location…** and choose the folder holding those files (`~/astap-d50/d50.pkg/Payload`) as the *Star database folder*.

### Linux (Debian/Ubuntu, x86_64; use the `aarch64`/`armhf` files on a Pi)

1. **The program.** Use either option:
   ```bash
   # Command-line only, no GUI dependencies:
   unzip astap_command-line_version_Linux_amd64.zip      # gives astap_cli
   sudo install -m 755 astap_cli /usr/local/bin/
   # or the full package, which installs /opt/astap/astap:
   sudo apt install ./astap_amd64.deb
   ```
2. **The star database:**
   ```bash
   sudo apt install ./d50_star_database.deb    # installs into /opt/astap
   ```
   Or unzip `d50_star_database.zip` into any folder and pick it with **Set ASTAP Location…**.
3. Check it: `astap_cli -h | head -3` (or `/opt/astap/astap -h`).

### Results on the 2026-11-28 frames (D50, M1 Mac)

- **Accuracy:** all 24 frames TSX solved also solved with ASTAP, within 1.3″ of TSX's positions.
- **Speed:** the first frame took 4.2 s, solved blind with no scale known. After that each solve took 0.1 s, once the scale is learned and Phase 3 hints with the previous position.
- **Shaky frames:** 4409 and 4410 (median elongation 1.86 and 2.02) are skipped by the shake check. 4410, the frame that hung TSX for minutes, can't be solved by ASTAP at any setting either, because its stars are smeared into multi-lobed trails. A frame like that has no position worth reporting.

### Where the app looks

- **Program:** first whatever you set with **Set ASTAP Location…**, then `astap_cli` and `astap` on your `PATH`, then `/Applications/ASTAP.app`, `~/Applications/ASTAP.app`, `/opt/astap/`, `/usr/local/bin/` and `/usr/bin/`.
- **Database:** first whatever you set, then the program's own folder, then `/srv/astap-databases/d50` (the observatory's shared squashfs volume, which holds every ASTAP database in its own folder), then `/usr/local/opt/astap` (macOS), `/opt/astap` and `/usr/share/astap/data` (Linux).
- **How a database is recognised:** by files named like `d50_0101.1476`.

Settings are saved in `config.json` (`astap_path`, `astap_db_dir`). Clear a field in the dialog to go back to searching automatically.

## Plate solving with astrometry.net

The app can also solve with astrometry.net's `solve-field`, if you already have its index files (`index-4107.fits`, `index-5203-00.fits`, ...). ASTAP can't read those files, and astrometry.net can't read ASTAP's.

How it searches:
- **Never from the header.** The RA/Dec in the FITS header come from the mount, and any WCS there may be stale, so both are ignored.
- **With a position hint (Phase 3):** one quick try within 15° of the last solve. If that fails, the app solves blind.
- **Blind:** first within ±20% of the known scale, then with no scale at all. A wrong **Image Scale** or a binning change costs a few seconds, not the solve.
- **Time limits:** each try has a CPU budget (5 s quick, 15 s for no scale) plus 10 s for reading indexes from a cold disk. After that, solve-field and its children are killed.

1. Install the solver. The index files are separate. On Debian/Ubuntu: `sudo apt install astrometry.net`. On macOS: `brew install astrometry-net`.
2. Point the app at the index folder if it isn't in a standard place. In `config.json`, add `"astrometry_index_dir": "/path/to/indexes"`. The app looks there first, then in `/usr/share/astrometry`, `/usr/local/astrometry/data`, `/usr/local/share/astrometry` and `/opt/homebrew/share/astrometry`. If `solve-field` isn't on your `PATH`, set `"solve_field_path"` too.
3. Pick the indexes for your field. Quads from about 10% to 100% of the field width get used. For a 0.6° field, index-5203 to 5206 and index-4107/4108 cover it.

### Choosing the solver

By default, `"plate_solver": "auto"` uses ASTAP when it's usable, then astrometry.net, then TSX Image Link. To force one, set `"plate_solver"` in `config.json` to `"astap"`, `"astrometry"` or `"tsx"`. The **Plate solver** line under the toolbar shows which solver is active.

## Workflow
1. Run the **Calibration Wizard** (optional, but required for "screw turn" metrics).
2. Configure your camera in TSX to take an appropriate image (e.g., 2-second exposure, correct filter, binned if necessary) that easily plate solves.
3. Point away from the pole, with room for the RA sweep. North of the zenith works well; avoid due East, due West, and overhead, where altitude and azimuth adjustments look alike.
   - **Move the Dec axis off its home position first.** What matters is the Dec the *mount* reports, which must be below 85° (60–75° is good). An unsynced mount at home reports about 90° even when the stars say otherwise, because the scope is parallel to the RA axis. Then an RA sweep only spins the field, and TSX's jog conversion blows up. The app checks this before it moves anything.
   - Each jog is checked against the mount's reported RA, and the sweep is aborted if the mount flips pier side.
4. Set **RA Sweep** (default 30°, 10-90°). This is the total RA axis rotation across the three points. Wider sweeps are more accurate.
5. Click **Start Alignment**. The app takes one frame before moving, to confirm that capture and plate solving work.
6. Turning a knob shakes the mount. Frames with trailed stars are detected (about 30 ms, on this computer) and never sent to the solver. TSX in particular can't cancel an All Sky solve, and it may hang for minutes on one. The readout updates again once the mount settles. With ASTAP, a solve that outlives 15 s is killed. With TSX, the app waits for TSX to finish instead of sending it commands it will refuse.
7. Follow the live instructions to zero out your Altitude and Azimuth errors! Azimuth is shown as the rotation of the mount itself, which is larger than the on-sky error by 1/cos(latitude).

The site's latitude, longitude, and elevation come from each frame's FITS header, so keep them correct in TSX. The log records the on-sky values for comparison with TPoint.

## Backfocus (corrector spacing) and tilt

The **Backfocus** tab measures whether a reducer/corrector, such as the Starizona SCT corrector on a C9.25, sits at the right distance from the sensor. It works the same way as the Aberration Inspector in [Hocus Focus](https://github.com/ghilios/hocus-focus) and KStars.

**How it works:**
1. The focuser steps through focus. At each position the app takes a frame with your TSX camera settings and measures star HFR in a 3×3 grid of regions.
2. A hyperbola fitted to each region's V-curve gives the position where that region is sharpest. With the spacing wrong, the corrector leaves the field curved, so the corners come to focus at a different position than the center. That difference is the backfocus error. A difference between left and right, or top and bottom, is tilt.
3. Every move ends going outward (the first after an approach from below), so focuser backlash is taken up the same way each time. Afterwards the focuser returns to where it started, approached the same way. The center's best focus is logged.

**Microns per step.** An SCT focuser that moves the primary mirror has no fixed microns per step, so the app measures it from the V-curve. Far from focus, a star is an annular blur disk of radius defocus/(2N). Its HFR slope therefore gives image-plane microns per step, from the focal ratio and central obstruction you enter. You can also type in a known value instead.

**Finding the right spacing.** Enter the spacing you measured with calipers in **Current spacing** before each sweep. Then change the spacing (1–2 mm is plenty) and sweep again. With runs at two or more spacings, the app fits the error against spacing and reports the spacing where the error is zero. That answer doesn't depend on microns per step or on which way your focuser counts. Within one run, the TOWARDS/AWAY wording follows Hocus Focus and KStars, and assumes a higher focuser position moves focus outward (there's a checkbox if yours doesn't).

Design notes, the math, what has been verified and the open items are in [BACKFOCUS_NOTES.md](BACKFOCUS_NOTES.md).

**Tips:**
- Focus roughly first, using the Focusing Tools tab.
- Choose a step size so that the ends of the sweep blur stars to about 3× their focused size, in the corners too. 11 points is a good default.
- Bin 1×1 or 2×2 in TSX, so focused stars span several pixels.
- Expose long enough to get at least a handful of stars in every corner. A field away from the Milky Way may need 5–10 s.
- The critical focus zone is ±2.44·N²·0.55 µm: ±53 µm at f/6.3 (the 2026-11-28 plate solves give 1470 mm on 235 mm of aperture).
- **Analyze Folder…** re-measures the frames of an earlier sweep. TSX's own @Focus frames also work, as long as each has `FOCPOS` in its header.

## Testing
`uv run pytest` is safe to run. `test_tsx_client_live.py` slews a real mount, so it only runs with `TSX_LIVE_TESTS=1` set.
