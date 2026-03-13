import math
import time

import cv2
import mediapipe as mp
import pyautogui


class EyeClickDetector:
    """Detects eye blinks and translates them into click actions."""

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.blink_threshold = 0.22
        self.last_blink_time = 0.0
        self.blink_cooldown = 0.4
        self.double_blink_window = 0.5
        self.blink_count = 0
        self.first_blink_time = 0.0
        self.status = "idle"

        # Indices for eye landmarks in MediaPipe Face Mesh
        self.left_eye_idxs = [33, 133, 159, 145]  # Outer, Inner, Top, Bottom
        self.right_eye_idxs = [263, 362, 386, 374]

    def _eye_ratio(self, landmarks, idxs, image_width, image_height):
        coords = [(int(landmarks[idx].x * image_width), int(landmarks[idx].y * image_height)) for idx in idxs]
        # horizontal distance
        hor = math.hypot(coords[0][0] - coords[1][0], coords[0][1] - coords[1][1])
        # vertical distance
        ver = math.hypot(coords[2][0] - coords[3][0], coords[2][1] - coords[3][1])
        if hor == 0:
            return 0.0
        return ver / hor

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {
                "action": "no face",
                "confidence": None,
                "details": {}
            }

        mesh = results.multi_face_landmarks[0].landmark
        h, w, _ = frame.shape

        # Draw eye landmarks for debug (green circles)
        for idx in self.left_eye_idxs + self.right_eye_idxs:
            x = int(mesh[idx].x * w)
            y = int(mesh[idx].y * h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

        left_ratio = self._eye_ratio(mesh, self.left_eye_idxs, w, h)
        right_ratio = self._eye_ratio(mesh, self.right_eye_idxs, w, h)

        ratio = (left_ratio + right_ratio) / 2.0

        now = time.time()

        # Detect blink (loosened threshold)
        if ratio < 0.25 and now - self.last_blink_time > self.blink_cooldown:
            # Register one blink in the window
            self.blink_count += 1
            self.last_blink_time = now

            # If a second blink occurs quickly, treat as double click
            if self.blink_count == 2 and now - self.first_blink_time < self.double_blink_window:
                pyautogui.doubleClick()
                self.status = "double blink"
                self.blink_count = 0
                cv2.putText(frame, "DOUBLE BLINK -> DOUBLE CLICK", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                # Start the double blink window on first blink
                if self.blink_count == 1:
                    self.first_blink_time = now
                    self.status = "single blink"
                    cv2.putText(frame, "SINGLE BLINK", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                self.status = "blink"

        # Reset blink count if window elapsed
        if self.blink_count > 0 and now - self.first_blink_time > self.double_blink_window:
            if self.blink_count == 1:
                pyautogui.click()
                self.status = "single click"
                cv2.putText(frame, "SINGLE CLICK", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            self.blink_count = 0

        # If no face or not blinking, keep open state
        if ratio >= 0.25 and self.status not in ("single blink", "double blink", "single click"):
            self.status = "open"

        result = {
            "action": self.status,
            "confidence": ratio,
            "details": {"eye_ratio": ratio}
        }
        return result
