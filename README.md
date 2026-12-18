# Video Loop Finder

A desktop app and Python library for automatically finding seamless visual loop points in video files.

Built with FFmpeg, NumPy, and PySide6, it batch-scans a folder of videos, ranks candidate start/end timestamps by both visual similarity and motion continuity, writes timestamp reports, and lets you inspect each candidate in a continuously looping preview window. Useful for creating looping background videos, Wallpaper Engine scenes, cinemagraphs, GIFs, OBS overlays, or checking footage for clean loop points.

![Video Loop Finder main window and looping preview](docs/screenshot.png)

## Highlights

- **Two-pass FFmpeg detection:** Fast coarse sampling narrows down candidates, then a fine pass checks exact source frames for tiled visual similarity (SSIM + color/exposure) and seam motion continuity (so oscillating motion doesn't false-match in reverse).
- **Batch folder scanning:** Scans all videos in a folder in parallel (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, `.wmv`, `.flv`, `.ts`, `.mts`, `.m2ts`).
- **Continuous loop preview:** Click any result to open a resizable preview window (up to 960px wide, muted) that loops indefinitely with **Pause / Resume**, **Restart**, and a per-loop progress bar so seams are easy to judge by eye.
- **Non-destructive reports:** Saves a `<video>.loops.txt` report beside each scanned file with exact source PTS timestamps (existing reports are preserved with numbered suffixes).
- **Standalone Python module:** `detector.py` has no Qt dependency and can be imported directly for scripts or automation.

## Requirements

- **Windows** (uses `launch.bat`; the Python app itself relies only on PySide6, NumPy, and FFmpeg)
- **Python 3.10+**
- **FFmpeg** with both `ffmpeg` and `ffprobe` available on `PATH`

## Setup

1. **Install Python 3.10+ and FFmpeg** (if you don't already have them). On Windows 10/11, the easiest way is with `winget` in PowerShell or Command Prompt:

   ```powershell
   winget install Python.Python.3.12
   winget install Gyan.FFmpeg
   ```

2. **Download and extract** the latest zip from the [Releases](https://github.com/Lightman/video-loop-finder/releases/latest) page (or clone this repo).
3. **Double-click `launch.bat`.** On the first run, it automatically creates `.venv`, installs `requirements.txt`, checks for FFmpeg, and starts the app. Subsequent launches start right away.

<details>
<summary>Manual setup (command line)</summary>

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

</details>

## Usage

1. Put the videos you want to check into one folder (subfolders are not scanned) and select it with **Browse…**.
2. Adjust the duration window and thresholds if needed, then click **Start scan**.
3. As each file finishes, its ranked candidates appear in the **Candidates** table and a `<video>.loops.txt` file is written next to the source video.
4. Select any candidate row (or click **Preview selected**) to open the resizable looping preview window. Use **Pause / Resume** or **Restart** to inspect the seam; closing the window stops playback, and temporary preview files are removed automatically on exit.
5. To review saved results later without rescanning, click **Load Results from TXT** and select one or more `.loops.txt` report files to load their candidates back into the table for previewing.

### Scan Settings

| Setting | Default | Description |
| --- | --- | --- |
| **Min / Max duration (s)** | `5.00` – `30.00` | Shortest and longest loop length to search for. |
| **Scan FPS** | `5.00` | Frame sampling rate for the first pass. Higher values catch shorter moments but take longer to scan. |
| **Results / file** | `10` | Maximum ranked candidates reported per video. |
| **Min Visual** | `0.950` | Minimum visual similarity (`0`–`1`) between start and end frames. Raise (e.g. `0.985`–`0.990`) for stricter matches, or lower if a scan returns no results. |
| **Min Motion** | `0.950` | Minimum motion continuity (`0`–`1`) across the loop seam. A candidate must pass both thresholds to be reported. |
| **Parallel files** | `Auto` | Number of videos scanned at once. Lower this if your CPU or disk gets saturated. |

Use **Set defaults** to restore the default settings.

### Tips & Notes

- **Timestamp convention:** Reported **start is inclusive** and **end is exclusive**, using decoded source PTS timestamps.
- **Visual only:** Scores are heuristic (`0`–`1`) and audio is excluded from both scoring and previews—always verify the looping preview (and check audio separately if needed) before cutting.
- **Layout & persistence:** Drag the divider between the file and candidate tables, resize columns or double-click column borders to auto-fit, and hover over truncated cells to view full paths or combined scores. Window geometry, columns, folder, and settings are saved between launches.

## Python API (No GUI)

`detector.py` can be used headlessly without PySide6:

```python
from pathlib import Path
from detector import Settings, scan, write_report

video = Path("clip.mp4")
settings = Settings(min_duration=5.0, max_duration=30.0, min_visual=0.95, min_motion=0.95)
info, results, reason = scan(video, settings)
report = write_report(video, info, settings, results, reason)
```

## Tests

Both test suites generate temporary sample videos and clean up after themselves:

```powershell
# Timing, scoring, motion direction, VFR/PTS, and report tests
.venv\Scripts\python.exe -m unittest -v test_detector.py

# Offscreen GUI smoke test (parallel scan, Unicode filename, preview, persisted UI state)
.venv\Scripts\python.exe test_app_smoke.py
```

## License

[MIT](LICENSE)
