import math

import cv2
import mediapipe as mp
import pyautogui


class FaceExpressionDetector:
    """Detects simple facial expressions and triggers shortcuts."""

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.last_trigger_time = 0
        self.trigger_cooldown = 1.0
        self.status = "idle"

        # Landmark indices for mouth
        self.top_lip = 13
        self.bottom_lip = 14
        self.left_mouth = 78
        self.right_mouth = 308

    def _distance(self, a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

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

        def coord(idx):
            return int(mesh[idx].x * w), int(mesh[idx].y * h)

        top = coord(self.top_lip)
        bottom = coord(self.bottom_lip)
        left = coord(self.left_mouth)
        right = coord(self.right_mouth)

        # Draw mouth landmarks for debug (blue circles)
        for pt in [top, bottom, left, right]:
            cv2.circle(frame, pt, 5, (255, 0, 0), -1)
        cv2.line(frame, top, bottom, (255, 0, 0), 2)
        cv2.line(frame, left, right, (255, 0, 0), 2)

        mouth_open = self._distance(top, bottom)
        mouth_width = self._distance(left, right)

        now = cv2.getTickCount() / cv2.getTickFrequency()

        # Simple mouth-open gesture (loosened threshold)
        if mouth_open > mouth_width * 0.3 and now - self.last_trigger_time > self.trigger_cooldown:
            pyautogui.press("space")
            self.last_trigger_time = now
            self.status = "mouth open -> space"
        else:
            self.status = "neutral"

        result = {
            "action": self.status,
            "confidence": (mouth_open / mouth_width if mouth_width > 0 else 0.0),
            "details": {"mouth_openness": mouth_open / mouth_width if mouth_width > 0 else 0.0}
        }
        return result
