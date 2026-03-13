import threading
import webbrowser
from flask import Flask, render_template, Response, jsonify, request
import pyautogui

# Disable failsafe to prevent accidental blocking
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.01

from camera import generate_frames, _camera_instance

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/status')
def status():
    if _camera_instance is None:
        return jsonify({
            "gesture": "offline",
            "blink": "offline",
            "expression": "offline",
            "camera": "offline"
        })

    status = dict(_camera_instance.status)
    status["camera"] = "error" if getattr(_camera_instance, "error", None) else "ok"

    if getattr(_camera_instance, "error", None):
        status["camera_error"] = _camera_instance.error

    return jsonify(status)


@app.route('/gesture', methods=['POST'])
def gesture_post():
    data = request.get_json(force=True, silent=True) or {}
    gesture = (data.get('gesture') or '').lower()

    if not gesture:
        return jsonify({'error': 'gesture required'}), 400

    if gesture in ('click', 'tap'):
        pyautogui.click()

    elif gesture in ('double_click', 'doubletap'):
        pyautogui.doubleClick()

    elif gesture == 'scroll_up':
        pyautogui.scroll(300)

    elif gesture == 'scroll_down':
        pyautogui.scroll(-300)

    elif gesture == 'move':
        x = data.get('x')
        y = data.get('y')

        if x is None or y is None:
            return jsonify({'error': 'x and y required'}), 400

        pyautogui.moveTo(int(x), int(y))

    else:
        return jsonify({'error': f'unknown gesture {gesture}'}), 400

    return jsonify({'gesture': gesture, 'status': 'ok'})


@app.route('/test')
def test_pyautogui():
    try:
        pyautogui.alert('PyAutoGUI working!')
        return jsonify({'status': 'ok'})
    except Exception as e:
        return jsonify({'error': str(e)})


def open_browser(url):
    webbrowser.open(url)


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"

    print("Starting VisionCursor AI server at", url)

    threading.Timer(1, open_browser, args=[url]).start()

    app.run(debug=True, host="0.0.0.0", port=5000)