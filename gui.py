"""
gui.py
Touch-friendly Tkinter GUI for the facial recognition attendance system.

Designed for a tablet-style touchscreen (~1024x600, no physical keyboard):
- The camera preview is embedded directly in the window (no separate
  OpenCV popup, no keyboard shortcuts like 'c'/'q').
- Every action is a large tappable button.
- A built-in on-screen keyboard appears for text entry.

Camera capture + face recognition run in a background thread
(CameraSession) and hand annotated frames to the GUI thread, which
polls them on a timer and renders them into an embedded preview.
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
from PIL import Image, ImageTk

from face_engine import FaceEngine
from attendance_manager import AttendanceManager

WINDOW_TITLE = "Attendance System"
ENCODINGS_PATH = "data/faces/encodings.pkl"
ATTENDANCE_DIR = "data/attendance"

# Change this if your device has more than one camera and the wrong
# one opens by default (0 = first camera Windows/Linux finds).
CAMERA_INDEX = 2

WINDOW_WIDTH = 1024
WINDOW_HEIGHT = 600
PREVIEW_WIDTH = 400
PREVIEW_HEIGHT = 260
FRAME_POLL_MS = 40  # ~25 fps preview refresh

BASE_FONT = ("Arial", 14)
BUTTON_FONT = ("Arial", 16, "bold")
HEADER_FONT = ("Arial", 22, "bold")
STATUS_FONT = ("Arial", 13)

BTN_PADX = 18
BTN_PADY = 14


# =====================================================================
# On-screen keyboard
# =====================================================================

class VirtualKeyboard(tk.Toplevel):
    """A simple QWERTY on-screen keyboard that types into a given Entry."""

    def __init__(self, master, target_entry, on_close=None):
        super().__init__(master)
        self.title("Keyboard")
        self.target_entry = target_entry
        self.on_close = on_close
        self.shift = False
        self.resizable(False, False)
        self.attributes("-topmost", True)
        self._build()

    def _build(self):
        rows = ["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm"]
        container = tk.Frame(self, padx=8, pady=8)
        container.pack()

        self.key_buttons = []
        for row_text in rows:
            row_frame = tk.Frame(container)
            row_frame.pack(pady=3)
            for ch in row_text:
                btn = tk.Button(
                    row_frame, text=ch, width=4, height=2, font=BASE_FONT,
                    command=lambda c=ch: self._insert(c),
                )
                btn.pack(side="left", padx=2)
                self.key_buttons.append((btn, ch))

        control_frame = tk.Frame(container)
        control_frame.pack(pady=6, fill="x")

        tk.Button(control_frame, text="Shift", width=7, height=2, font=BASE_FONT,
                  command=self._toggle_shift).pack(side="left", padx=3)
        tk.Button(control_frame, text="Space", width=22, height=2, font=BASE_FONT,
                  command=lambda: self._insert(" ")).pack(side="left", padx=3)
        tk.Button(control_frame, text="Backspace", width=10, height=2, font=BASE_FONT,
                  command=self._backspace).pack(side="left", padx=3)
        tk.Button(control_frame, text="Done", width=8, height=2, font=BUTTON_FONT,
                  command=self._close).pack(side="left", padx=3)

    def _toggle_shift(self):
        self.shift = not self.shift
        for btn, ch in self.key_buttons:
            btn.config(text=ch.upper() if self.shift else ch.lower())

    def _insert(self, ch):
        char = ch.upper() if self.shift else ch.lower()
        self.target_entry.insert(tk.END, char)

    def _backspace(self):
        current = self.target_entry.get()
        if current:
            self.target_entry.delete(len(current) - 1, tk.END)

    def _close(self):
        if self.on_close:
            self.on_close()
        self.destroy()


# =====================================================================
# Background camera session (runs in its own thread)
# =====================================================================

class CameraSession:
    """
    Runs the webcam loop in a background thread.

    mode='enroll': waits for explicit capture requests (from a button tap)
                   and stores a face encoding under `name` each time.
    mode='scan':   continuously recognizes faces and auto-marks attendance.

    The GUI thread polls `get_frame_for_display()` and `get_status()`
    on a timer instead of touching OpenCV/dlib directly.
    """

    def __init__(self, engine, attendance, mode, name=None, camera_index=CAMERA_INDEX):
        self.engine = engine
        self.attendance = attendance
        self.mode = mode
        self.name = name
        self.camera_index = camera_index

        self._lock = threading.Lock()
        self._latest_frame = None
        self._status_message = "Starting camera..."
        self.samples_captured = 0
        self.attendance_updated = threading.Event()  # set whenever someone new is marked present

        self._capture_requested = threading.Event()
        self._stop_requested = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_requested.set()

    def request_capture(self):
        if self.mode == "enroll":
            self._capture_requested.set()

    def is_running(self):
        return self._thread.is_alive()

    def get_frame_for_display(self):
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_status(self):
        with self._lock:
            return self._status_message

    def _set_status(self, text):
        with self._lock:
            self._status_message = text

    def _run(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # Fall back to default backend in case CAP_DSHOW isn't supported
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self._set_status(
                f"Could not open camera index {self.camera_index}. "
                "Check the connection, or change CAMERA_INDEX at the top of gui.py."
            )
            return

        self._set_status("Camera ready.")

        while not self._stop_requested.is_set():
            ok, frame = cap.read()
            if not ok:
                self._set_status("Lost the camera feed.")
                break

            if self.mode == "enroll":
                display = frame.copy()
                cv2.putText(
                    display, f"Samples captured: {self.samples_captured}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2,
                )
                with self._lock:
                    self._latest_frame = display

                if self._capture_requested.is_set():
                    self._capture_requested.clear()
                    success, message = self.engine.add_encoding_from_frame(self.name, frame)
                    if success:
                        self.samples_captured += 1
                    self._set_status(message)

            elif self.mode == "scan":
                results = self.engine.recognize_faces_in_frame(frame)
                display = frame.copy()

                for name, (top, right, bottom, left), confidence in results:
                    color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(display, (left, top), (right, bottom), color, 2)
                    label = name if name == "Unknown" else f"{name} ({confidence:.0%})"
                    cv2.putText(
                        display, label, (left, max(20, top - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                    )
                    if name != "Unknown":
                        newly_marked = self.attendance.mark_present(name)
                        if newly_marked:
                            self.attendance.export_json(self.engine.get_roster())
                            self.attendance_updated.set()

                with self._lock:
                    self._latest_frame = display

        cap.release()


# =====================================================================
# Main application
# =====================================================================

class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.minsize(800, 480)
        try:
            self.root.state("zoomed")  # start maximized (Windows); falls back gracefully elsewhere
        except tk.TclError:
            pass

        self.engine = FaceEngine(encodings_path=ENCODINGS_PATH)
        self.attendance = AttendanceManager(export_dir=ATTENDANCE_DIR)

        self.active_session = None      # current CameraSession, if any
        self.keyboard = None            # currently open VirtualKeyboard, if any
        self._poll_job = None

        self._configure_styles()
        self._build_layout()
        self._show_screen("dashboard")
        self._refresh_dashboard()

    # -----------------------------------------------------------
    # Styling (bigger everything, for touch)
    # -----------------------------------------------------------

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Nav.TButton", font=BUTTON_FONT, padding=(BTN_PADX, BTN_PADY))
        style.configure("Action.TButton", font=BUTTON_FONT, padding=(BTN_PADX, BTN_PADY))
        style.configure("Treeview", font=BASE_FONT, rowheight=36)
        style.configure("Treeview.Heading", font=BUTTON_FONT)

    # -----------------------------------------------------------
    # Layout: sidebar nav + stacked full-size screens
    # -----------------------------------------------------------

    def _build_layout(self):
        self.sidebar = tk.Frame(self.root, width=220, bg="#2b2b3d")
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        self.content = tk.Frame(self.root)
        self.content.pack(side="right", fill="both", expand=True)

        nav_items = [
            ("Dashboard", "dashboard"),
            ("Add Person", "add"),
            ("Remove Person", "remove"),
            ("Take Attendance", "scan"),
        ]
        for label, key in nav_items:
            btn = tk.Button(
                self.sidebar, text=label, font=BUTTON_FONT, fg="white", bg="#3d3d55",
                activebackground="#54547a", activeforeground="white",
                relief="flat", height=3, command=lambda k=key: self._show_screen(k),
            )
            btn.pack(fill="x", padx=10, pady=8)

        self.screens = {}
        for key in ("dashboard", "add", "remove", "scan"):
            frame = tk.Frame(self.content)
            frame.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.screens[key] = frame

        self._build_dashboard_screen(self.screens["dashboard"])
        self._build_add_screen(self.screens["add"])
        self._build_remove_screen(self.screens["remove"])
        self._build_scan_screen(self.screens["scan"])

    def _show_screen(self, key):
        # Leaving the add/scan screens should stop any running camera session
        if key not in ("add", "scan"):
            self._stop_active_session()
        self.screens[key].tkraise()
        if key == "dashboard":
            self._refresh_dashboard()
        if key == "remove":
            self._refresh_roster_list()

    # -----------------------------------------------------------
    # Dashboard screen
    # -----------------------------------------------------------

    def _build_dashboard_screen(self, frame):
        tk.Label(frame, text="Dashboard", font=HEADER_FONT).pack(pady=(20, 10))

        stats = tk.Frame(frame)
        stats.pack(pady=6)

        self.total_label = tk.Label(stats, text="Total: 0", font=BUTTON_FONT)
        self.total_label.pack(side="left", padx=20)
        self.present_label = tk.Label(stats, text="Present: 0", font=BUTTON_FONT, fg="green")
        self.present_label.pack(side="left", padx=20)
        self.absent_label = tk.Label(stats, text="Absent: 0", font=BUTTON_FONT, fg="red")
        self.absent_label.pack(side="left", padx=20)

        columns = ("name", "status", "time")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=9)
        self.tree.heading("name", text="Name")
        self.tree.heading("status", text="Status")
        self.tree.heading("time", text="Time Marked")
        self.tree.column("name", width=280)
        self.tree.column("status", width=160)
        self.tree.column("time", width=160)
        self.tree.pack(padx=20, pady=10, fill="both", expand=True)

        btn_row = tk.Frame(frame)
        btn_row.pack(pady=14)
        ttk.Button(btn_row, text="Refresh", style="Action.TButton",
                   command=self._refresh_dashboard).pack(side="left", padx=12)
        ttk.Button(btn_row, text="Export attendance.json", style="Action.TButton",
                   command=self._export_attendance).pack(side="left", padx=12)

        self.export_status_label = tk.Label(frame, text="", font=STATUS_FONT, fg="gray")
        self.export_status_label.pack(pady=4)

    def _refresh_dashboard(self):
        roster = self.engine.get_roster()
        summary = self.attendance.get_summary(roster)

        self.total_label.config(text=f"Total: {summary['total_registered']}")
        self.present_label.config(text=f"Present: {summary['total_present']}")
        self.absent_label.config(text=f"Absent: {summary['total_absent']}")

        for row in self.tree.get_children():
            self.tree.delete(row)
        for person in summary["people"]:
            self.tree.insert("", "end", values=(
                person["name"], person["status"].capitalize(), person["time_marked"] or "-",
            ))

    def _export_attendance(self):
        roster = self.engine.get_roster()
        path = self.attendance.export_json(roster)
        self.export_status_label.config(text=f"Exported to: {path}")
        self._refresh_dashboard()

    # -----------------------------------------------------------
    # Add Person screen
    # -----------------------------------------------------------

    def _build_add_screen(self, frame):
        tk.Label(frame, text="Add Person", font=HEADER_FONT).pack(pady=(12, 6))

        name_row = tk.Frame(frame)
        name_row.pack(pady=4)
        tk.Label(name_row, text="Name:", font=BUTTON_FONT).pack(side="left", padx=8)
        self.add_name_entry = tk.Entry(name_row, font=BASE_FONT, width=24)
        self.add_name_entry.pack(side="left", padx=8)
        self.add_name_entry.bind("<FocusIn>", lambda e: self._open_keyboard(self.add_name_entry))

        btn_row = tk.Frame(frame)
        btn_row.pack(pady=6)
        self.add_start_btn = ttk.Button(btn_row, text="Start Camera", style="Action.TButton",
                                         command=self._start_add_person)
        self.add_start_btn.pack(side="left", padx=10)
        self.add_capture_btn = ttk.Button(btn_row, text="Capture Sample", style="Action.TButton",
                                           command=self._capture_sample, state="disabled")
        self.add_capture_btn.pack(side="left", padx=10)
        self.add_finish_btn = ttk.Button(btn_row, text="Finish & Save", style="Action.TButton",
                                          command=self._finish_add_person, state="disabled")
        self.add_finish_btn.pack(side="left", padx=10)

        self.add_status_label = tk.Label(frame, text="Enter a name, then tap Start Camera.",
                                          font=STATUS_FONT, fg="gray", wraplength=600, justify="center")
        self.add_status_label.pack(pady=6)

        self.add_preview_label = tk.Label(frame, bg="black", width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
        self.add_preview_label.pack(pady=6)

    def _start_add_person(self):
        name = self.add_name_entry.get().strip()
        if not name:
            messagebox.showwarning("Missing name", "Please enter a name before starting the camera.")
            return
        if self.engine.person_exists(name):
            if not messagebox.askyesno("Already enrolled",
                                        f"'{name}' already has samples saved. Add more samples for them?"):
                return

        self._stop_active_session()
        self.active_session = CameraSession(self.engine, self.attendance, mode="enroll", name=name)
        self.active_session.start()

        self.add_start_btn.config(state="disabled")
        self.add_capture_btn.config(state="normal")
        self.add_finish_btn.config(state="normal")
        self.add_name_entry.config(state="disabled")

        self._poll_camera_preview(self.add_preview_label, self.add_status_label)

    def _capture_sample(self):
        if self.active_session:
            self.active_session.request_capture()

    def _finish_add_person(self):
        name = self.add_name_entry.get().strip()
        samples = self.active_session.samples_captured if self.active_session else 0
        self._stop_active_session()

        self.add_start_btn.config(state="normal")
        self.add_capture_btn.config(state="disabled")
        self.add_finish_btn.config(state="disabled")
        self.add_name_entry.config(state="normal")
        self.add_preview_label.config(image="", bg="black")
        self.add_status_label.config(text=f"Saved {samples} sample(s) for {name}." if samples
                                      else "No samples were captured.")
        self.add_name_entry.delete(0, tk.END)
        self._refresh_dashboard()

    # -----------------------------------------------------------
    # Remove Person screen
    # -----------------------------------------------------------

    def _build_remove_screen(self, frame):
        tk.Label(frame, text="Remove Person", font=HEADER_FONT).pack(pady=(20, 10))

        self.remove_listbox = tk.Listbox(frame, font=BASE_FONT, width=40, height=12)
        self.remove_listbox.pack(pady=10)

        ttk.Button(frame, text="Remove Selected", style="Action.TButton",
                   command=self._remove_selected_person).pack(pady=10)

    def _refresh_roster_list(self):
        self.remove_listbox.delete(0, tk.END)
        for name in self.engine.get_roster():
            self.remove_listbox.insert(tk.END, name)

    def _remove_selected_person(self):
        selection = self.remove_listbox.curselection()
        if not selection:
            messagebox.showwarning("No selection", "Please select a person to remove.")
            return
        name = self.remove_listbox.get(selection[0])
        if not messagebox.askyesno("Confirm removal", f"Remove '{name}' from the roster?"):
            return
        success, message = self.engine.remove_person(name)
        self.attendance.unmark(name)
        messagebox.showinfo("Remove Person", message)
        self._refresh_roster_list()
        self._refresh_dashboard()

    # -----------------------------------------------------------
    # Take Attendance screen
    # -----------------------------------------------------------

    def _build_scan_screen(self, frame):
        tk.Label(frame, text="Take Attendance", font=HEADER_FONT).pack(pady=(12, 6))

        self.scan_toggle_btn = ttk.Button(frame, text="Start Scanning", style="Action.TButton",
                                           command=self._toggle_scanning)
        self.scan_toggle_btn.pack(pady=6)

        self.scan_status_label = tk.Label(frame, text="Idle", font=STATUS_FONT, fg="gray")
        self.scan_status_label.pack(pady=4)

        self.scan_preview_label = tk.Label(frame, bg="black", width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
        self.scan_preview_label.pack(pady=6)

    def _toggle_scanning(self):
        if self.active_session and self.active_session.is_running():
            self._stop_active_session()
            self.scan_toggle_btn.config(text="Start Scanning")
            self.scan_preview_label.config(image="", bg="black")
            self.scan_status_label.config(text="Idle")
            return

        if not self.engine.get_roster():
            messagebox.showwarning("Empty roster", "Add at least one person before taking attendance.")
            return

        self.active_session = CameraSession(self.engine, self.attendance, mode="scan")
        self.active_session.start()
        self.scan_toggle_btn.config(text="Stop Scanning")
        self._poll_camera_preview(self.scan_preview_label, self.scan_status_label, is_scan=True)

    # -----------------------------------------------------------
    # Shared camera helpers
    # -----------------------------------------------------------

    def _poll_camera_preview(self, preview_label, status_label, is_scan=False):
        """Repeatedly pull the latest frame from active_session and render it."""
        session = self.active_session
        if session is None:
            return

        frame = session.get_frame_for_display()
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).resize((PREVIEW_WIDTH, PREVIEW_HEIGHT))
            photo = ImageTk.PhotoImage(image)
            preview_label.configure(image=photo, width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
            preview_label.image = photo  # keep a reference, else it gets garbage-collected

        status_label.config(text=session.get_status())

        if is_scan and session.attendance_updated.is_set():
            session.attendance_updated.clear()
            self._refresh_dashboard()

        if session.is_running():
            self._poll_job = self.root.after(
                FRAME_POLL_MS, self._poll_camera_preview, preview_label, status_label, is_scan
            )

    def _stop_active_session(self):
        if self._poll_job is not None:
            self.root.after_cancel(self._poll_job)
            self._poll_job = None
        if self.active_session is not None:
            self.active_session.stop()
            self.active_session = None

    # -----------------------------------------------------------
    # On-screen keyboard helper
    # -----------------------------------------------------------

    def _open_keyboard(self, entry_widget):
        if self.keyboard is not None:
            return

        def on_close():
            self.keyboard = None

        self.keyboard = VirtualKeyboard(self.root, entry_widget, on_close=on_close)