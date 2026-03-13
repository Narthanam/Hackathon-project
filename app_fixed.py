import subprocess
import sys
import threading
import webbrowser
import json
import time

# Ensure required dependencies are available (auto-install if missing)
try:
    from flask import Flask, render_template, Response, jsonify, request
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
    from flask import Flask, render_template, Response, jsonify, request

import pyautogui

# PyAutoGUI setup for gesture control (disable failsafe to prevent blocking)
pyautogui.FAILSAFE = False  # Move mouse to top-left corner manually to stop if needed
pyautogui.PAUSE = 0.01

from camera import VideoCamera, generate_frames, _camera_instance

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )

@app.route('/status')
def status():
    """Return the latest status from the vision detectors."""
    if _camera_instance is None:
        return jsonify({
            "gesture": "offline",
            "blink": "offline",
            "expression": "offline",
            "camera": "offline",
        })

    status = dict(_camera_instance.status)
    status["camera"] = "error" if getattr(_camera_instance, "error", None) else "ok"
    if getattr(_camera_instance, "error", None):
        status["camera_error"] = _camera_instance.error

    return jsonify(status)

@app.route('/status/detailed')
def status_detailed():
    """Full rich gesture status with confidence and details."""
    if _camera_instance is None:
        return jsonify({"error": "camera offline"})
    return jsonify(_camera_instance.status)

@app.route('/history')
def history():
    """Recent gesture history (last 5 events)."""
    if _camera_instance is None or not hasattr(_camera_instance, 'history'):
        return jsonify([])
    return jsonify([dict(event) for event in _camera_instance.history])

@app.route('/gesture', methods=['POST'])
def gesture_post():
    """Accept a posted gesture command and perform a system action."""
    data = request.get_json(force=True, silent=True) or {}
    gesture = (data.get('gesture') or '').lower()

    if not gesture:
        return jsonify({'error': 'gesture required'}), 400

    # map common gesture names to actions
    if gesture in ('click', 'tap'):
        pyautogui.click()
    elif gesture in ('double_click', 'doubletap', 'double tap'):
        pyautogui.doubleClick()
    elif gesture in ('scroll_up', 'scroll up'):
        pyautogui.scroll(300)
    elif gesture in ('scroll_down', 'scroll down'):
        pyautogui.scroll(-300)
    elif gesture == 'move':
        x = data.get('x')
        y = data.get('y')
        if x is None or y is None or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return jsonify({'error': 'x and y required (numbers) for move'}), 400
        try:
            pyautogui.moveTo(int(x), int(y))
        except Exception as e:
            return jsonify({'error': f'move failed: {str(e)}'}), 400
    else:
        return jsonify({'error': f'unknown gesture: {gesture}'}), 400

    return jsonify({'gesture': gesture, 'status': 'ok'})

@app.route('/events')
def events():
    """Server-Sent Events for real-time status updates."""
    def stream():
        while True:
            if _camera_instance:
                yield f"data: {json.dumps(_camera_instance.status, default=str)}\n\n"
            time.sleep(0.05)
    return Response(stream(), mimetype='text/event-stream')

@app.route('/test')
def test_pyautogui():
    """Test if pyautogui is working (shows alert)."""
    try:
        pyautogui.alert('PyAutoGUI is working! Gestures should now control mouse.', 'Test', 'OK')
        return jsonify({'status': 'test sent'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def _open_browser(url: str, delay: float = 1.0):
    """Open the browser after a short delay to ensure the server is ready."""
    def _target():
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Timer(delay, _target).start()

if __name__ == '__main__':
    host = '0.0.0.0'
    port = 5000
    url = f'http://127.0.0.1:{port}'

    print(f"Starting VisionCursor AI server at {url}")
    print("Open the URL above in your browser. If you can't reach it, ensure the firewall is not blocking port 5000.")

    # Pre-initialize the camera/core components so status is available immediately.
    try:
        if _camera_instance is None:
            _camera_instance = VideoCamera()
    except Exception as e:
        print(f"[VisionCursor] Warning: failed to initialize camera on startup: {e}")

    _open_browser(url)
    app.run(debug=True, host=host, port=port, use_reloader=False)
