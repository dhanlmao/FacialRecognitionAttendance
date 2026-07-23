# Facial Recognition Attendance System

A desktop app (Tkinter GUI + OpenCV + `face_recognition`) that lets you:

- **Add a person** to the roster (enroll their face via webcam)
- **Remove a person** from the roster
- **Take attendance** — scan faces live, auto-marking people present
- **Export attendance** as JSON so other programs can read who's present/absent
- See **total registered** vs **total present** at a glance

## 1. Install dependencies

`face_recognition` depends on `dlib`, which needs to compile from source unless
you get a prebuilt wheel, so installation needs a tiny bit of care.

### Windows
1. Install **CMake**: https://cmake.org/download/ (add to PATH during install)
2. Install **Visual Studio Build Tools** (C++ build tools workload):
   https://visualstudio.microsoft.com/visual-cpp-build-tools/
3. Then:
   ```
   pip install -r requirements.txt
   ```
   If `dlib` still fails to build, install a prebuilt wheel matching your
   Python version from https://github.com/z-mahmud22/Dlib_Windows_Python3.x
   first (`pip install <wheel file>`), then re-run the command above.

### macOS
```bash
brew install cmake
pip install -r requirements.txt
```

### Linux (Debian/Ubuntu)
```bash
sudo apt install build-essential cmake libopenblas-dev liblapack-dev
pip install -r requirements.txt
```

## 2. Run

```bash
python main.py
```

## 3. Using the app

The GUI is touch-friendly: a sidebar of large buttons switches between
screens, the camera preview is embedded directly in the window, and every
action is a big tappable button — no keyboard shortcuts needed. Tapping the
Name field pops up an on-screen keyboard for devices with no physical
keyboard attached.

**Add Person** — tap the Name field (on-screen keyboard appears), type a
name, tap "Done" on the keyboard, then tap "Start Camera". The live preview
appears in the window. Tap "Capture Sample" 3–5 times from slightly
different angles/expressions (more samples = better accuracy), then tap
"Finish & Save".

**Remove Person** — tap someone in the list, tap "Remove Selected". This
deletes their stored face data and clears today's attendance mark for them.

**Take Attendance** — tap "Start Scanning". The embedded preview shows live
recognition, drawing a green box + name when matched (red box + "Unknown"
otherwise). Each newly recognized person is marked present with a timestamp
and the JSON file is re-exported instantly. Tap "Stop Scanning" to end.

**Dashboard** — shows total registered, total present, total absent, and a
live table of everyone's status. "Export attendance.json" lets you manually
re-export at any time.

### If the wrong camera opens
Change `CAMERA_INDEX` near the top of `gui.py` (default `0` = first camera
found). Try `1`, `2`, etc. if your device has more than one.

## 4. Where the data lives

```
data/
  faces/
    encodings.pkl              # stored face encodings (per person)
  attendance/
    attendance_2026-07-23.json # one file per day, auto-generated
```

A new attendance file starts automatically each day — nobody carries over
from the previous day.

### JSON format

```json
{
  "date": "2026-07-23",
  "generated_at": "2026-07-23T09:15:32",
  "total_registered": 25,
  "total_present": 18,
  "total_absent": 7,
  "people": [
    { "name": "Alice", "status": "present", "time_marked": "09:03:12" },
    { "name": "Bob",   "status": "absent",  "time_marked": null }
  ]
}
```

Any other program can just read this file to know who's present.

## Notes / things worth knowing

- Matching uses face-distance thresholding (`tolerance=0.5` in
  `face_engine.py`). Lower it (e.g. `0.45`) for stricter matching if you get
  false positives with similar-looking people; raise it slightly if genuine
  matches are being missed in poor lighting.
- Re-scanning someone who is already marked present does nothing (keeps
  their original time) — no duplicate entries.
- On macOS, if the camera window doesn't appear or freezes, it's a known
  quirk of OpenCV's `imshow` occasionally wanting to run on the main thread.
  If you hit this, the simplest fix is running the "Add Person"/"Take
  Attendance" camera loop as a standalone script rather than from a
  background thread — happy to adapt this if you run into it.
- Only one face should be in frame while enrolling a new person, but the
  attendance scanner handles multiple people at once fine.