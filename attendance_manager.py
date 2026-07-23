"""
attendance_manager.py
Tracks who has been marked present today and exports the
attendance sheet to a JSON file that other programs can read.
"""

import os
import json
import threading
from datetime import datetime


class AttendanceManager:
    def __init__(self, export_dir="data/attendance"):
        self.export_dir = export_dir
        os.makedirs(self.export_dir, exist_ok=True)
        self.lock = threading.Lock()
        # { name: "HH:MM:SS" }  -- only people marked present today live here
        self.present_today = {}
        self.today_str = self._today()
        self._load_today_if_exists()

    def _today(self):
        return datetime.now().strftime("%Y-%m-%d")

    def _today_path(self):
        return os.path.join(self.export_dir, f"attendance_{self.today_str}.json")

    def _load_today_if_exists(self):
        """If the app was restarted the same day, resume from the saved file."""
        path = self._today_path()
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                for person in data.get("people", []):
                    if person.get("status") == "present" and person.get("time_marked"):
                        self.present_today[person["name"]] = person["time_marked"]
            except (json.JSONDecodeError, OSError):
                pass

    def _roll_over_if_new_day(self):
        current = self._today()
        if current != self.today_str:
            self.today_str = current
            self.present_today = {}
            self._load_today_if_exists()

    def mark_present(self, name):
        """
        Mark `name` present right now (idempotent — re-scanning an
        already-present person just keeps their original time).
        Returns True if this was a NEW mark, False if already marked.
        """
        self._roll_over_if_new_day()
        with self.lock:
            if name in self.present_today:
                return False
            self.present_today[name] = datetime.now().strftime("%H:%M:%S")
            return True

    def unmark(self, name):
        with self.lock:
            self.present_today.pop(name, None)

    def is_present(self, name):
        return name in self.present_today

    def get_summary(self, roster):
        """
        roster: full list of enrolled names (from FaceEngine).
        Returns dict with counts and per-person status.
        """
        self._roll_over_if_new_day()
        with self.lock:
            people = []
            for name in sorted(roster):
                if name in self.present_today:
                    people.append({
                        "name": name,
                        "status": "present",
                        "time_marked": self.present_today[name],
                    })
                else:
                    people.append({
                        "name": name,
                        "status": "absent",
                        "time_marked": None,
                    })

            total_registered = len(roster)
            total_present = len(self.present_today)

            return {
                "date": self.today_str,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "total_registered": total_registered,
                "total_present": total_present,
                "total_absent": total_registered - total_present,
                "people": people,
            }

    def export_json(self, roster, path=None):
        """Write the current attendance summary to a JSON file."""
        summary = self.get_summary(roster)
        target = path or self._today_path()
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        with open(target, "w") as f:
            json.dump(summary, f, indent=2)
        return target