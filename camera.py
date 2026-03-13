import time
import threading
import cv2
import numpy as np

from collections import deque
from gesture_control import GestureController
from eye_click import EyeClickDetector
from face_expression import FaceExpressionDetector


def _safe_open_video_capture(index, backend=None, timeout=2.0):
    """Open a cv2.VideoCapture with a timeout to avoid hangs."""

    cap_container = {"cap": None}
    done = threading.Event()

    def _open():
        try:
            if backend is None:
                cap_container["cap"] = cv2.VideoCapture(index)
            else:
                cap_container["cap"] = cv2.VideoCapture(index, backend)
        except Exception:
            cap_container["cap"] = None
        finally:
            done.set()

    thread = threading.Thread(target=_open, daemon=True)
    thread.start()

    if not done.wait(timeout):
        cap = cap_container.get("cap")
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return None

    return cap_container.get("cap")


def _find_working_camera(max_index=4, backends=None):
    """Try to find a working camera index by probing multiple devices and backends."""
    if backends is None:
        # On Windows, try MSMF first (more modern) then DSHOW as a fallback.
        backends = [None, cv2.CAP_MSMF, cv2.CAP_DSHOW]

    for backend in backends:
        for idx in range(max_index + 1):
            cap = _safe_open_video_capture(idx, backend=backend, timeout=1.5)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue

            # Try grabbing a frame quickly
            success, _ = cap.read()
            if success:
                backend_name = "default" if backend is None else str(backend)
                print(f"[VisionCursor] Using camera index {idx} (backend={backend_name})")
                return cap
            cap.release()
    return None


class VideoCamera:
    """Handles webcam capture and runs AI detectors on each frame."""

    def __init__(self, src=0):
        # Initialize webcam (try default first, then fallback to various backends)
        self.cap = _safe_open_video_capture(src, timeout=2.0)
        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                self.cap.release()
            self.cap = _find_working_camera(max_index=6)

        if self.cap is None or not self.cap.isOpened():
            self.error = (
                "Failed to open webcam.\n"
                "Check if the camera is connected or used by another app.\n"
                "Close other apps using the camera and try again."
            )
            print("[VisionCursor] ERROR: Webcam could not be opened")
            self.cap = None
        else:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.error = None

        # Initialize detectors safely
        try:
            self.gesture = GestureController()
        except Exception as e:
            print("Gesture module error:", e)
            self.gesture = None

        try:
            self.eye_click = EyeClickDetector()
        except Exception as e:
            print("Eye click module error:", e)
            self.eye_click = None

        try:
            self.face_expression = FaceExpressionDetector()
        except Exception as e:
            print("Face expression module error:", e)
            self.face_expression = None

        self.last_time = time.time()
        self.fps = 0
        self.history = deque(maxlen=5)
        self.last_status = None

        self.status = {
            "gesture": {"action": "idle", "confidence": None, "details": {}},
            "blink": {"action": "idle", "confidence": None, "details": {}},
            "expression": {"action": "idle", "confidence": None, "details": {}},
            "camera": "ok"
        }

    def __del__(self):
        try:
            self.cap.release()
        except Exception:
            pass

    def update_fps(self):

        now = time.time()
        delta = now - self.last_time

        if delta > 0:
            self.fps = 1.0 / delta

        self.last_time = now

    def draw_overlay(self, frame):

        y = 20

        for key, value in self.status.items():
            if key == 'camera':
                cv2.putText(
                    frame,
                    f"{key}: {value}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
            else:
                action = value['action'] if isinstance(value, dict) else str(value)
                conf = value.get('confidence', '')
                conf_text = f" ({conf:.2f})" if isinstance(conf, (int, float)) and conf is not None else ''
                cv2.putText(
                    frame,
                    f"{key}: {action}{conf_text}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
            y += 25

        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

    def get_frame(self):

        # If camera error show message
        if self.error or self.cap is None:
            frame = np.zeros((480, 640, 3), dtype="uint8")
            y = 200
            for line in (self.error or "No camera available").split("\n"):
                cv2.putText(
                    frame,
                    line,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
                y += 30
            ret, buffer = cv2.imencode(".jpg", frame)
            return buffer.tobytes()

        success, frame = self.cap.read()
        if not success or frame is None:
            time.sleep(0.01)
            return None

        # Mirror frame for natural interaction
        frame = cv2.flip(frame, 1)

        # Run gesture detector
        if self.gesture:
            try:
                gesture_result = self.gesture.process(frame)
                self.status["gesture"] = gesture_result
            except Exception as e:
                self.status["gesture"] = {"action": f"error:{str(e)}", "confidence": None, "details": {}}

        # Run blink detector
        if self.eye_click:
            try:
                blink_result = self.eye_click.process(frame)
                self.status["blink"] = blink_result
            except Exception as e:
                self.status["blink"] = {"action": f"error:{str(e)}", "confidence": None, "details": {}}

        # Run expression detector
        if self.face_expression:
            try:
                expression_result = self.face_expression.process(frame)
                self.status["expression"] = expression_result
            except Exception as e:
                self.status["expression"] = {"action": f"error:{str(e)}", "confidence": None, "details": {}}

        # Append to history if status changed
        current_tuple = tuple((k, tuple(v.items()) if isinstance(v, dict) else v) for k, v in self.status.items() if k != 'camera')
        if current_tuple != self.last_status:
            self.history.append(self.status.copy())
            self.last_status = current_tuple

        # Update FPS
        self.update_fps()

        # Draw overlay
        self.draw_overlay(frame)

        # History count
        cv2.putText(
            frame,
            f"History: {len(self.history)}/5",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

        # Encode frame
        ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

        return buffer.tobytes()


# Global shared camera instance
_camera_instance = None


def generate_frames():

    global _camera_instance

    if _camera_instance is None:
        _camera_instance = VideoCamera()

    while True:

        frame = _camera_instance.get_frame()

        if frame is None:
            time.sleep(0.01)
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        )