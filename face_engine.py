"""
face_engine.py
Handles all face detection / encoding / matching logic.
Uses the `face_recognition` library (dlib under the hood).
"""

import os
import pickle
import numpy as np
import face_recognition


class FaceEngine:
    """
    Stores known face encodings on disk and provides methods to
    add people, remove people, and match a webcam frame against
    the known roster.
    """

    def __init__(self, encodings_path="data/faces/encodings.pkl", tolerance=0.5):
        self.encodings_path = encodings_path
        self.tolerance = tolerance  # lower = stricter match
        # known_faces: { name: [encoding1, encoding2, ...] }
        self.known_faces = {}
        self._load()

    # ---------- persistence ----------

    def _load(self):
        if os.path.exists(self.encodings_path):
            with open(self.encodings_path, "rb") as f:
                self.known_faces = pickle.load(f)
        else:
            self.known_faces = {}

    def _save(self):
        os.makedirs(os.path.dirname(self.encodings_path), exist_ok=True)
        with open(self.encodings_path, "wb") as f:
            pickle.dump(self.known_faces, f)

    # ---------- roster management ----------

    def get_roster(self):
        """Return sorted list of all enrolled names."""
        return sorted(self.known_faces.keys())

    def person_exists(self, name):
        return name in self.known_faces

    def add_encoding_from_frame(self, name, frame):
        """
        Detect a face in `frame` (BGR OpenCV image), compute its
        encoding, and store it under `name`. Returns (success, message).
        Multiple calls for the same name accumulate encodings, which
        improves matching accuracy (different angles/lighting).
        """
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])  # BGR -> RGB, contiguous for dlib
        face_locations = face_recognition.face_locations(rgb_frame)

        if len(face_locations) == 0:
            return False, "No face detected. Make sure your face is clearly visible."
        if len(face_locations) > 1:
            return False, "Multiple faces detected. Only one person should be in frame."

        encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        if not encodings:
            return False, "Could not compute a face encoding. Try again with better lighting."

        encoding = encodings[0]
        self.known_faces.setdefault(name, []).append(encoding)
        self._save()
        return True, f"Captured sample #{len(self.known_faces[name])} for {name}."

    def remove_person(self, name):
        if name in self.known_faces:
            del self.known_faces[name]
            self._save()
            return True, f"{name} removed from the roster."
        return False, f"{name} was not found in the roster."

    # ---------- recognition ----------

    def recognize_faces_in_frame(self, frame):
        """
        Given a BGR OpenCV frame, return a list of tuples:
        (name_or_'Unknown', (top, right, bottom, left), confidence)
        """
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        results = []

        # Flatten known faces into a single list of (name, encoding) for comparison
        all_names = []
        all_encodings = []
        for name, enc_list in self.known_faces.items():
            for enc in enc_list:
                all_names.append(name)
                all_encodings.append(enc)

        for location, face_encoding in zip(face_locations, face_encodings):
            name = "Unknown"
            confidence = 0.0

            if all_encodings:
                distances = face_recognition.face_distance(all_encodings, face_encoding)
                best_idx = np.argmin(distances)
                best_distance = distances[best_idx]

                if best_distance <= self.tolerance:
                    name = all_names[best_idx]
                    confidence = max(0.0, 1.0 - best_distance)

            results.append((name, location, confidence))

        return results