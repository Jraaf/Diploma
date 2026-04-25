"""
webcam_streamer.py
==================
Captures /dev/video0 (or webcam index 0) and serves MJPEG at:
  http://0.0.0.0:8080/stream  — consumed by fall_detector.py
  http://0.0.0.0:8080/health  — used by Docker healthcheck

Run inside the 'webcam' Docker container, OR directly on Windows host
(when device passthrough to Docker is not available):
  python webcam_streamer.py
"""
import threading
import time
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("webcam_streamer")

# ── Webcam state — shared between threads ─────────────────────────────────
_lock = threading.Lock()
_cap: cv2.VideoCapture | None = None
_ready = False   # True once at least one frame has been captured


def _open_cap() -> cv2.VideoCapture:
    """Keep retrying until the webcam opens."""
    while True:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            # Warm up: read and discard one frame to confirm it really works
            ok, _ = cap.read()
            if ok:
                log.info("Webcam opened on index 0")
                return cap
            cap.release()
        log.warning("Webcam not ready — retrying in 3 s...")
        time.sleep(3)


def _capture_loop():
    """Background thread: keeps the latest frame in _latest_frame."""
    global _cap, _ready
    _cap = _open_cap()
    while True:
        ok, frame = _cap.read()
        if not ok:
            log.warning("Frame read failed — reopening webcam...")
            with _lock:
                _cap.release()
                _cap = _open_cap()
            continue
        with _lock:
            _latest_frame[0] = frame
            _ready = True


_latest_frame: list = [None]
_t = threading.Thread(target=_capture_loop, daemon=True)
_t.start()

# Wait until the first frame is available before starting the HTTP server
log.info("Waiting for first frame...")
while not _ready:
    time.sleep(0.1)
log.info("First frame ready — starting HTTP server")


# ── HTTP server ───────────────────────────────────────────────────────────

class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass   # silence per-request logs

    def do_GET(self):
        if self.path == "/stream":
            self._stream()
        elif self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")
        else:
            self.send_response(404)
            self.end_headers()

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        while True:
            with _lock:
                frame = _latest_frame[0]

            if frame is None:
                time.sleep(0.05)
                continue

            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue

            try:
                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + jpg.tobytes()
                    + b"\r\n"
                )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break   # client disconnected


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 8080), StreamHandler)
    log.info("MJPEG stream → http://0.0.0.0:8080/stream")
    log.info("Health check  → http://0.0.0.0:8080/health")
    server.serve_forever()
