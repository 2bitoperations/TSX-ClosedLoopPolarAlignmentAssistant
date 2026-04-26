# TSX-CLPA Naming and Architectural Convention

The TSX Closed-Loop Polar Alignment Assistant (TSX-CLPA) adheres to standard Python (PEP 8) conventions and enforces a strict architectural separation of concerns.

## Naming Conventions
- **Files/Modules**: `snake_case.py` (e.g., `focus_engine.py`, `tsx_client.py`).
- **Classes**: `PascalCase` (e.g., `FocusEngine`, `TSXClient`).
- **Functions/Methods/Variables**: `snake_case` (e.g., `calculate_fwhm`, `total_error`).

## Architectural Domains (File Suffixes)
To maintain a reasonable and highly scalable codebase, the project categorizes modules into three primary domains:

1. **`*_engine.py` (The Brains)**
   - **Purpose**: Pure mathematical calculation, algorithmic logic, and computer vision.
   - **Characteristics**: These classes (e.g., `MathEngine`, `FocusEngine`) should be hardware-agnostic and ideally UI-agnostic. They take raw data arrays (e.g., FITS numpy arrays, coordinate floats) and return calculated metrics (e.g., arcminute offsets, Bahtinov errors).
   - **Performance**: High-performance decorators (like Numba's `@jit`) live exclusively here.

2. **`*_controller.py` (The Orchestrators)**
   - **Purpose**: State machines and asynchronous hardware loops.
   - **Characteristics**: These classes (e.g., `FocusController`, `AlignmentController`) inherit from `QThread`. They manage the flow of data: pulling images from `TSXClient`, passing them to the `Engines`, and emitting PyQt `Signals` back to the UI.

3. **`*_window.py` / `*_dialog.py` (The UI)**
   - **Purpose**: PyQt6 Layouts and Event Handling.
   - **Characteristics**: (e.g., `MainWindow`, `IPDialog`). Exclusively responsible for rendering data and catching user input. They do not run blocking loops or complex math.

4. **`tsx_client.py` (The Hardware Abstraction)**
   - **Purpose**: The sole interface boundary between Python and the external TheSkyX TCP socket.

## Testing
- Tests are prefixed with `test_` and mirror the target file (e.g., `test_focus_engine.py`). They are executed via `pytest`.
