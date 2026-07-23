"""
gui.py
Tkinter GUI for the facial recognition attendance system.

Camera work (enrollment + live recognition) runs in a background
thread and shows an OpenCV window. Tkinter handles the roster,
dashboard, and export controls. This split keeps the GUI responsive
and avoids fighting Tkinter for the video frame.
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import cv2

from face_engine import FaceEngine
from attendance_manager import AttendanceManager

WINDOW_TITLE = "Facial Recognition Attendance System"
ENCODINGS_PATH = "data/faces/encodings.pkl"
ATTENDANCE_DIR = "data/attendance"


class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("620x520")
        self.root.resizable(False, False)

        self.engine = FaceEngine(encodings_path=ENCODINGS_PATH)
        self.attendance = AttendanceManager(export_dir=ATTENDANCE_DIR)

        # camera thread control
        self.camera_thread = None
        self.stop_camera_flag = threading.Event()

        self._build_ui()
        self._refresh_roster_list()
        self._refresh_dashboard()

    # ---------------------------------------------------------
    # UI construction
    # ---------------------------------------------------------

    def _build_ui(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.dashboard_tab = ttk.Frame(notebook)
        self.add_tab = ttk.Frame(notebook)
        self.remove_tab = ttk.Frame(notebook)
        self.scan_tab = ttk.Frame(notebook)

        notebook.add(self.dashboard_tab, text="Dashboard")
        notebook.add(self.add_tab, text="Add Person")
        notebook.add(self.remove_tab, text="Remove Person")
        notebook.add(self.scan_tab, text="Take Attendance")

        self._build_dashboard_tab()
        self._build_add_tab()
        self._build_remove_tab()
        self._build_scan_tab()

    def _build_dashboard_tab(self):
        frame = self.dashboard_tab

        stats_frame = ttk.Frame(frame)
        stats_frame.pack(fill="x", pady=10)

        self.total_label = ttk.Label(stats_frame, text="Total in class: 0", font=("Arial", 13, "bold"))
        self.total_label.pack(side="left", padx=15)

        self.present_label = ttk.Label(stats_frame, text="Present: 0", font=("Arial", 13, "bold"), foreground="green")
        self.present_label.pack(side="left", padx=15)

        self.absent_label = ttk.Label(stats_frame, text="Absent: 0", font=("Arial", 13, "bold"), foreground="red")
        self.absent_label.pack(side="left", padx=15)

        columns = ("name", "status", "time")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=14)
        self.tree.heading("name", text="Name")
        self.tree.heading("status", text="Status")
        self.tree.heading("time", text="Time Marked")
        self.tree.column("name", width=200)
        self.tree.column("status", width=120)
        self.tree.column("time", width=150)
        self.tree.pack(fill="both", expand=True, padx=10, pady=5)

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill="x", pady=8)

        ttk.Button(btn_frame, text="Refresh", command=self._refresh_dashboard).pack(side="left", padx=10)
        ttk.Button(btn_frame, text="Export attendance.json", command=self._export_attendance).pack(side="left", padx=10)

        self.export_status_label = ttk.Label(frame, text="", foreground="gray")
        self.export_status_label.pack(pady=4)

    def _build_add_tab(self):
        frame = self.add_tab

        ttk.Label(frame, text="Enroll a new person", font=("Arial", 14, "bold")).pack(pady=15)

        name_frame = ttk.Frame(frame)
        name_frame.pack(pady=5)
        ttk.Label(name_frame, text="Name:").pack(side="left", padx=5)
        self.add_name_entry = ttk.Entry(name_frame, width=30)
        self.add_name_entry.pack(side="left", padx=5)

        instructions = (
            "1. Enter the person's name above.\n"
            "2. Click 'Open Camera & Capture'.\n"
            "3. A camera window will open — press 'c' to capture a sample\n"
            "   (capture 3-5 samples from slightly different angles for\n"
            "   best accuracy), then press 'q' when done."
        )
        ttk.Label(frame, text=instructions, justify="left").pack(pady=15)

        ttk.Button(frame, text="Open Camera & Capture", command=self._start_add_person).pack(pady=10)

        self.add_status_label = ttk.Label(frame, text="", foreground="gray", wraplength=500, justify="left")
        self.add_status_label.pack(pady=10)

    def _build_remove_tab(self):
        frame = self.remove_tab

        ttk.Label(frame, text="Remove a person from the roster", font=("Arial", 14, "bold")).pack(pady=15)

        self.remove_listbox = tk.Listbox(frame, width=40, height=15)
        self.remove_listbox.pack(pady=10)

        ttk.Button(frame, text="Remove Selected", command=self._remove_selected_person).pack(pady=10)

    def _build_scan_tab(self):
        frame = self.scan_tab

        ttk.Label(frame, text="Live Attendance Scan", font=("Arial", 14, "bold")).pack(pady=15)

        instructions = (
            "Click 'Start Scanning' to open the camera. Anyone recognized\n"
            "will be automatically marked present with a timestamp.\n"
            "Press 'q' in the camera window to stop scanning."
        )
        ttk.Label(frame, text=instructions, justify="left").pack(pady=10)

        self.scan_button = ttk.Button(frame, text="Start Scanning", command=self._toggle_scanning)
        self.scan_button.pack(pady=15)

        self.scan_status_label = ttk.Label(frame, text="Idle", foreground="gray")
        self.scan_status_label.pack(pady=10)

    # ---------------------------------------------------------
    # Dashboard
    # ---------------------------------------------------------

    def _refresh_dashboard(self):
        roster = self.engine.get_roster()
        summary = self.attendance.get_summary(roster)

        self.total_label.config(text=f"Total in class: {summary['total_registered']}")
        self.present_label.config(text=f"Present: {summary['total_present']}")
        self.absent_label.config(text=f"Absent: {summary['total_absent']}")

        for row in self.tree.get_children():
            self.tree.delete(row)
        for person in summary["people"]:
            self.tree.insert("", "end", values=(
                person["name"],
                person["status"].capitalize(),
                person["time_marked"] or "-",
            ))

        self._refresh_roster_list()

    def _refresh_roster_list(self):
        self.remove_listbox.delete(0, tk.END)
        for name in self.engine.get_roster():
            self.remove_listbox.insert(tk.END, name)

    def _export_attendance(self):
        roster = self.engine.get_roster()
        path = self.attendance.export_json(roster)
        self.export_status_label.config(text=f"Exported to: {path}")
        self._refresh_dashboard()

    # ---------------------------------------------------------
    # Add person
    # ---------------------------------------------------------

    def _start_add_person(self):
        name = self.add_name_entry.get().strip()
        if not name:
            messagebox.showwarning("Missing name", "Please enter a name before capturing.")
            return

        if self.camera_thread and self.camera_thread.is_alive():
            messagebox.showinfo("Camera busy", "A camera session is already running.")
            return

        self.add_status_label.config(text=f"Opening camera for {name}... look at the camera window.")
        self.camera_thread = threading.Thread(target=self._run_add_person_camera, args=(name,), daemon=True)
        self.camera_thread.start()

    def _run_add_person_camera(self, name):
        cap = cv2.VideoCapture(2)
        if not cap.isOpened():
            self._set_label_threadsafe(self.add_status_label, "Could not open webcam. Check your camera connection.")
            return

        samples_captured = 0
        window_name = f"Add Person: {name}  (c = capture, q = quit)"

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            display = frame.copy()
            cv2.putText(display, f"Samples captured: {samples_captured}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "Press 'c' to capture, 'q' to finish", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                success, message = self.engine.add_encoding_from_frame(name, frame)
                if success:
                    samples_captured += 1
                self._set_label_threadsafe(self.add_status_label, message)
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyWindow(window_name)

        final_msg = f"Done. Captured {samples_captured} sample(s) for {name}."
        self._set_label_threadsafe(self.add_status_label, final_msg)
        self.root.after(0, self._refresh_dashboard)

    # ---------------------------------------------------------
    # Remove person
    # ---------------------------------------------------------

    def _remove_selected_person(self):
        selection = self.remove_listbox.curselection()
        if not selection:
            messagebox.showwarning("No selection", "Please select a person to remove.")
            return

        name = self.remove_listbox.get(selection[0])
        confirm = messagebox.askyesno("Confirm removal", f"Remove '{name}' from the roster? This cannot be undone.")
        if not confirm:
            return

        success, message = self.engine.remove_person(name)
        self.attendance.unmark(name)
        messagebox.showinfo("Remove Person", message)
        self._refresh_dashboard()

    # ---------------------------------------------------------
    # Take attendance (live scanning)
    # ---------------------------------------------------------

    def _toggle_scanning(self):
        if self.camera_thread and self.camera_thread.is_alive():
            self.stop_camera_flag.set()
            self.scan_button.config(text="Start Scanning")
            self.scan_status_label.config(text="Stopping...")
            return

        if not self.engine.get_roster():
            messagebox.showwarning("Empty roster", "Add at least one person before taking attendance.")
            return

        self.stop_camera_flag.clear()
        self.scan_button.config(text="Stop Scanning")
        self.scan_status_label.config(text="Scanning... press 'q' in the camera window to stop.")
        self.camera_thread = threading.Thread(target=self._run_scanning_camera, daemon=True)
        self.camera_thread.start()

    def _run_scanning_camera(self):
        cap = cv2.VideoCapture(2)
        if not cap.isOpened():
            self._set_label_threadsafe(self.scan_status_label, "Could not open webcam. Check your camera connection.")
            self.root.after(0, lambda: self.scan_button.config(text="Start Scanning"))
            return

        window_name = "Attendance Scan (q = stop)"

        while not self.stop_camera_flag.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            results = self.engine.recognize_faces_in_frame(frame)

            for name, (top, right, bottom, left), confidence in results:
                color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

                label = name if name == "Unknown" else f"{name} ({confidence:.0%})"
                cv2.putText(frame, label, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if name != "Unknown":
                    newly_marked = self.attendance.mark_present(name)
                    if newly_marked:
                        self.attendance.export_json(self.engine.get_roster())
                        self.root.after(0, self._refresh_dashboard)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        cap.release()
        cv2.destroyWindow(window_name)
        self.stop_camera_flag.clear()
        self.root.after(0, lambda: self.scan_button.config(text="Start Scanning"))
        self._set_label_threadsafe(self.scan_status_label, "Idle")

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    def _set_label_threadsafe(self, label, text):
        self.root.after(0, lambda: label.config(text=text))