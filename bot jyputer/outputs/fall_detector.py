"""
fall_detector.py — Production inference module
================================================
Reads a video stream, buffers FRAMES_PER_CLIP frames, runs the
MobileNetV3+LSTM model, and on a fall:
  • Shows a big red alert in the live browser preview
  • Saves a snapshot to debug_frames/
  • POSTs a JSON alert to the .NET backend
  • POSTs to ESP32 /fall endpoint (WiFi light)
  • Writes '1' to Arduino serial port (USB light)

── OBS Studio setup ──────────────────────────────────────────────────────
  OBS Settings → Stream
    Service     : WHIP
    Server      : http://localhost:8889/live/whip
    Bearer Token: (leave empty)

  Then docker compose up   →  fall detector reads rtsp://mediamtx:8554/live

── Browser preview ───────────────────────────────────────────────────────
  http://localhost:9090/preview   — annotated MJPEG stream
  http://localhost:9090/status    — JSON: is_fall / confidence / last_fall

── Other sources ─────────────────────────────────────────────────────────
  SOURCE=0                                   webcam index 0
  SOURCE=http://192.168.1.50/stream          ESP32-CAM MJPEG
  SOURCE=rtsp://192.168.1.50:554/stream      RTSP camera
  SOURCE=rtmp://rtmp/live/stream             OBS via nginx-rtmp (default)
"""

import argparse
import json
import os
import threading
import time
import logging
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import requests

try:
    import serial
    _SERIAL_AVAILABLE = True
except ImportError:
    _SERIAL_AVAILABLE = False

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("fall_detector")

# ── FFmpeg / libavcodec configuration ─────────────────────────────────────
# H264 decode errors ("error while decoding MB X Y, bytestream -N") are logged
# by libavcodec at AV_LOG_ERROR (16) whenever an RTP packet is lost mid-NAL.
# They are harmless — _is_valid_frame() + the consecutive-bad-frame guard in
# the grab thread already handle the resulting corrupted frames.
#
# LOGLEVEL=8 (AV_LOG_FATAL) silences the error-level decode messages.
#
# NOTE: do NOT use fflags=+discardcorrupt here.  When FFmpeg discards a
# corrupt frame it makes cap.read() return (False, None).  That increments
# consecutive_bad in the grab thread, and with the RTP packet-loss bursts
# typical of WebRTC the grab thread hits the 10-bad-frames limit quickly,
# triggering endless reconnects and preventing the clip buffer from ever
# filling → "Buffering..." forever.  The existing _is_valid_frame() guard
# already handles garbled frames without causing reconnects.
#
# setdefault so a user-provided env var is never overridden.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    # rtsp_transport;tcp  — force TCP RTSP (belt+suspenders, mediamtx already uses TCP)
    # stimeout;2000000    — 2-second socket read timeout; prevents cap.read() from
    #                       blocking indefinitely when a 300-packet WebRTC burst
    #                       stalls the H264 decoder.  The grab thread's 10-second
    #                       window still absorbs normal burst recovery.
    "rtsp_transport;tcp|stimeout;2000000",
)

# ── Constants ─────────────────────────────────────────────────────────────
IMG_SIZE        = 112
FRAMES_PER_CLIP = 8
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]
_DEBUG_SAVE_EVERY = 30      # save segmentation debug frame every N clips
_FALL_OVERLAY_S   = 4.0    # seconds the red overlay stays on screen

PREPROCESS = T.Compose([
    T.ToTensor(),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ── Video capture helpers ─────────────────────────────────────────────────

def _open_capture_blocking(source) -> cv2.VideoCapture:
    """Raw VideoCapture open — may block indefinitely for RTMP with no publisher."""
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        src = str(source)
        if src.lower().startswith(("rtmp://", "rtsp://")):
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        elif src.lower().startswith("http"):
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
        else:
            cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _open_capture(source, timeout_s: float = 7.0) -> cv2.VideoCapture | None:
    """
    Open VideoCapture and verify it returns at least one frame — with a hard
    timeout so the process never hangs when an RTMP stream has no publisher yet.

    Returns the opened VideoCapture on success, or None on timeout/failure.
    The caller should retry after a short sleep.
    """
    cap_ref: list[cv2.VideoCapture | None] = [None]
    ok_ref:  list[bool]                    = [False]

    def _worker():
        try:
            cap = _open_capture_blocking(source)
            if not cap.isOpened():
                return
            # Read one frame to confirm data is actually flowing
            ok, _ = cap.read()
            if ok:
                cap_ref[0] = cap
                ok_ref[0]  = True
            else:
                cap.release()
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout_s)

    if not ok_ref[0]:
        # Thread still blocked (timeout) or returned with no data
        return None
    return cap_ref[0]


# ── MJPEG preview server ──────────────────────────────────────────────────

class MJPEGPreview:
    """
    Serves the latest annotated frame as MJPEG at /preview
    and a JSON status dict at /status.

    Runs in a daemon thread — attach to FallDetector via .push().
    """

    def __init__(self, port: int = 9090):
        self._port  = port
        self._lock  = threading.Lock()
        self._frame : np.ndarray | None = None
        self._status = {
            "is_fall"    : False,
            "confidence" : 0.0,
            "last_fall"  : None,
            "source"     : "",
        }

    def push(self, annotated_frame: np.ndarray, status: dict):
        with self._lock:
            self._frame = annotated_frame.copy()
            self._status.update(status)

    def push_placeholder(self, msg: str = "Waiting for stream..."):
        """Push a dark frame with a status message so the browser always has something to show."""
        h, w = 480, 854
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)
        # Centered text
        font      = cv2.FONT_HERSHEY_SIMPLEX
        scale     = 1.0
        thickness = 2
        (tw, th), _ = cv2.getTextSize(msg, font, scale, thickness)
        tx = (w - tw) // 2
        ty = (h + th) // 2
        cv2.putText(img, msg, (tx, ty), font, scale, (180, 180, 180), thickness, cv2.LINE_AA)
        # Timestamp bottom-right
        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(img, ts, (w - 100, h - 16), font, 0.5, (100, 100, 100), 1, cv2.LINE_AA)
        with self._lock:
            self._frame = img

    def start(self):
        preview = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_): pass   # silence request logs

            def do_GET(self):
                if self.path in ("/", "/preview"):
                    self._mjpeg()
                elif self.path == "/status":
                    self._json_status()
                else:
                    self.send_response(404); self.end_headers()

            def _mjpeg(self):
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                last_sent = None
                while True:
                    with preview._lock:
                        frame = preview._frame
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    # Only re-encode when the frame object changes (avoids CPU spike)
                    if frame is not last_sent:
                        ok, jpg = cv2.imencode(
                            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if not ok:
                            continue
                        last_sent = frame
                    try:
                        self.wfile.write(
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n"
                            + jpg.tobytes()
                            + b"\r\n"
                        )
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    # Cap preview at ~30 fps
                    time.sleep(0.033)

            def _json_status(self):
                with preview._lock:
                    data = dict(preview._status)
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

        try:
            server = HTTPServer(("0.0.0.0", self._port), _Handler)
        except OSError as exc:
            log.error(f"Cannot start preview server on port {self._port}: {exc}")
            log.error("Is another process already using that port? Try a different PREVIEW_PORT.")
            return

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        # Push a placeholder immediately so the browser has something to show
        # before the video stream connects.
        self.push_placeholder("Waiting for OBS stream...")

        log.info("=" * 60)
        log.info(f"  Preview:  http://localhost:{self._port}/preview")
        log.info(f"  Status:   http://localhost:{self._port}/status")
        log.info("  Open the preview URL in your browser to watch live.")
        log.info("=" * 60)


# ── Frame annotation ──────────────────────────────────────────────────────

def _annotate_frame(
    frame        : np.ndarray,
    result       : dict,
    show_seg     : bool,
    fall_until_ts: float,
    source_label : str,
    consecutive_count    : int = 0,
    consecutive_required : int = 2,
) -> np.ndarray:
    """Draw detection overlays onto the frame. Returns the annotated copy."""
    vis = frame.copy()
    now = time.time()

    # ── Segmentation overlay ─────────────────────────────────────────────
    if show_seg and result.get("fg_mask") is not None:
        green = np.zeros_like(vis)
        green[:, :, 1] = result["fg_mask"]
        vis = cv2.addWeighted(vis, 0.75, green, 0.25, 0)
        if result.get("crop_rect") is not None:
            x1, y1, x2, y2 = result["crop_rect"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # ── Fall alert overlay (stays on for _FALL_OVERLAY_S seconds) ────────
    if now < fall_until_ts:
        # Full-frame red tint
        red = np.zeros_like(vis)
        red[:] = (0, 0, 220)
        vis = cv2.addWeighted(vis, 0.45, red, 0.55, 0)

        h, w = vis.shape[:2]
        box_w, box_h = 520, 120
        bx = (w - box_w) // 2
        by = (h - box_h) // 2

        # Dark box for text readability
        cv2.rectangle(vis, (bx, by), (bx + box_w, by + box_h),
                      (0, 0, 0), -1)
        cv2.rectangle(vis, (bx, by), (bx + box_w, by + box_h),
                      (0, 0, 255), 3)

        cv2.putText(vis, "FALL DETECTED",
                    (bx + 30, by + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.7, (255, 255, 255), 3,
                    cv2.LINE_AA)
        conf = result.get("confidence", 0.0)
        cv2.putText(vis, f"Confidence: {conf:.1%}",
                    (bx + 90, by + 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 220, 220), 2,
                    cv2.LINE_AA)

    elif result.get("buffer_full"):
        conf = result.get("confidence", 0.0)
        if consecutive_count > 0:
            # Warn: fall streak accumulating
            label = f"Possible fall: {consecutive_count}/{consecutive_required}  {conf:.2f}"
            cv2.putText(vis, label, (12, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 165, 255), 2,
                        cv2.LINE_AA)
        else:
            label = f"OK  {conf:.2f}"
            cv2.putText(vis, label, (12, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 210, 0), 2,
                        cv2.LINE_AA)
    elif result.get("warmup"):
        pct = result.get("warmup_pct", 0)
        # Progress bar
        bar_w = int(vis.shape[1] * 0.4)
        filled = int(bar_w * pct / 100)
        cv2.rectangle(vis, (10, 20), (10 + bar_w, 44), (60, 60, 60), -1)
        cv2.rectangle(vis, (10, 20), (10 + filled, 44), (0, 200, 200), -1)
        cv2.putText(vis, f"Warming up: {pct}%", (14, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1,
                    cv2.LINE_AA)
    else:
        cv2.putText(vis, "Buffering...", (12, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200, 200, 0), 2,
                    cv2.LINE_AA)

    # ── Camera motion indicator (only shown when buffer was actually cleared) ─
    if result.get("cam_reset"):
        cv2.putText(vis, "CAM MOVE - buffer cleared",
                    (12, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2,
                    cv2.LINE_AA)

    # ── Source watermark ─────────────────────────────────────────────────
    cv2.putText(vis, source_label,
                (12, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1,
                cv2.LINE_AA)

    return vis


# ── Main detector class ───────────────────────────────────────────────────

class FallDetector:
    """
    Real-time fall detector.

    Parameters
    ----------
    model_path        : path to fall_detector_optimized.pt (TorchScript)
    backend_url       : HTTP endpoint for JSON alerts
    threshold         : fall confidence threshold [0, 1]
    camera_id         : identifier string in the alert payload
    alert_cooldown_s  : minimum seconds between consecutive alerts
    serial_port       : Arduino serial port (COM3 / /dev/ttyUSB0)
    serial_baud       : baud rate for serial
    arduino_url       : ESP32 base URL for WiFi light (http://IP)
    headless          : skip cv2.imshow (required in Docker)
    show_segmentation : overlay fg-mask in the live preview
    debug_frames_dir  : dir to save annotated debug frames
    preview_port      : port for the MJPEG preview HTTP server (0 = disabled)
    """

    def __init__(
        self,
        model_path        : str,
        backend_url       : str   = "http://localhost:5000/api/fall-alert",
        threshold         : float = 0.97,
        camera_id         : str   = "cam-01",
        alert_cooldown_s  : float = 5.0,
        serial_port       : str   = None,
        serial_baud       : int   = 9600,
        arduino_url       : str   = None,
        headless          : bool  = False,
        show_segmentation : bool  = False,
        debug_frames_dir  : str   = None,
        preview_port      : int   = 9090,
        warmup_frames        : int   = 200,
        consecutive_falls    : int   = 3,
        cam_motion_threshold : float = 0.45,
        near_miss_threshold  : float = 0.65,
    ):
        # ── Model + device selection ──────────────────────────────────────
        # Try CUDA first.  TorchScript LSTM models traced on CPU have their
        # hidden-state initialisation baked in as CPU tensors, so a forward
        # pass on CUDA raises "Input and hidden tensors are not at the same
        # device".  We detect this and fall back to CPU automatically.
        # Re-export the model on CUDA (see re_export_cuda.py) to enable GPU.
        desired_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def _load_model(path, device):
            m = torch.jit.load(path, map_location=device)
            m.eval()
            return m

        try:
            self.model  = _load_model(model_path, desired_device)
            self.device = desired_device
            if desired_device.type == "cuda":
                # Smoke-test: one forward pass to catch hidden-state device mismatch
                # Shape must match training: (batch, FRAMES_PER_CLIP, C, IMG_SIZE, IMG_SIZE)
                dummy = torch.zeros(1, FRAMES_PER_CLIP, 3, IMG_SIZE, IMG_SIZE,
                                    device=self.device)
                with torch.no_grad():
                    _ = self.model(dummy)
            log.info(f"Model loaded on {self.device}")
        except RuntimeError as exc:
            if desired_device.type == "cuda" and "device" in str(exc).lower():
                log.warning(
                    "Model was traced on CPU — hidden-state device mismatch on CUDA. "
                    "Falling back to CPU.  Run re_export_cuda.py to fix this."
                )
                self.device = torch.device("cpu")
                self.model  = _load_model(model_path, self.device)
                log.info("Model loaded on cpu (fallback)")
            else:
                raise RuntimeError(
                    f"Cannot load TorchScript model from {model_path}\n"
                    f"Make sure it was exported with torch.jit.trace/script.\n"
                    f"Error: {exc}"
                ) from exc

        # Use all available CPU cores when running on CPU
        if self.device.type == "cpu":
            n = os.cpu_count() or 4
            torch.set_num_threads(n)
            log.info(f"CPU inference — torch threads: {n}")

        self.threshold        = threshold
        self.backend_url      = backend_url
        self.camera_id        = camera_id
        self.alert_cooldown_s = alert_cooldown_s
        self._last_alert_ts   = 0.0
        self._fall_until_ts   = 0.0   # controls red overlay duration
        self.arduino_url      = arduino_url.rstrip("/") if arduino_url else None
        self.headless         = headless
        self.show_segmentation = show_segmentation

        # ── Debug frame output ──
        self._debug_dir = None
        if debug_frames_dir:
            self._debug_dir = Path(debug_frames_dir)
            self._debug_dir.mkdir(parents=True, exist_ok=True)
            (self._debug_dir / "falls").mkdir(exist_ok=True)
            (self._debug_dir / "cam_move").mkdir(exist_ok=True)
            (self._debug_dir / "near_miss").mkdir(exist_ok=True)
            log.info(f"Debug frames → {self._debug_dir}")

        self._buffer        = deque(maxlen=FRAMES_PER_CLIP)
        self._frame_counter = 0

        # Cause 1 fix: skip inference until background model is warmed up.
        # MOG2 needs ~200 frames to build a stable background; any prediction
        # before that is based on garbage segmentation crops.
        self._warmup_frames = warmup_frames
        log.info(f"Warmup:            {warmup_frames} frames before inference starts")

        # Cause 2 fix: require N consecutive clips to all predict 'fall'
        # before firing an alert. A single-clip false positive is suppressed.
        self._consecutive_required = consecutive_falls
        self._consecutive_count    = 0
        log.info(f"Consecutive falls: {consecutive_falls} clips required before alert")

        self._cam_motion_threshold  = cam_motion_threshold
        self._near_miss_threshold   = near_miss_threshold
        self._last_near_miss_ts     = 0.0
        self._last_cam_move_save_ts = 0.0   # throttle cam_move debug saves

        # Streak counter: require N consecutive high-fg frames before treating
        # them as real camera motion and clearing the buffer.  A single
        # corrupted H264 frame (from one RTP packet-loss burst) typically
        # produces one high-fg frame; a real camera pan produces many.
        self._cam_move_streak = 0
        self._bg_warmup_remaining = 0  # frames left to suppress cam_move after MOG2 reset
        log.info(f"Camera motion threshold: {cam_motion_threshold:.0%} fg ratio")
        log.info(f"Near-miss threshold:     {near_miss_threshold:.0%} (saves debug frames)")

        # ── Background subtractor for person segmentation ──
        # history=500  → smoother, more stable background model
        # varThreshold=40 → less sensitive to small lighting/noise changes
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=40, detectShadows=False
        )

        # ── MJPEG preview server ──
        self._preview: MJPEGPreview | None = None
        if preview_port > 0:
            self._preview = MJPEGPreview(preview_port)
            self._preview.start()

        # ── Arduino serial ──
        self._serial = None
        if serial_port:
            if not _SERIAL_AVAILABLE:
                log.warning("pyserial not installed — serial light disabled")
            else:
                try:
                    self._serial = serial.Serial(
                        serial_port, baudrate=serial_baud, timeout=1)
                    time.sleep(2)
                    log.info(f"Arduino on {serial_port} @ {serial_baud} baud")
                except Exception as exc:
                    log.error(f"Cannot open serial port {serial_port}: {exc}")

    # ── Segmentation ──────────────────────────────────────────────────────

    def _reset_bg_sub(self):
        """Create a fresh MOG2 model (called after camera motion)."""
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=40, detectShadows=False
        )
        # Fresh MOG2 has no background model yet — every pixel is "foreground".
        # Suppress cam_move signals for 30 frames so MOG2 can silently rebuild
        # without triggering another reset and looping forever.
        self._bg_warmup_remaining = 30
        self._cam_move_streak = 0

    def _segment_person(self, bgr: np.ndarray):
        """
        MOG2 background subtraction → clean mask → largest person-like blob.

        Returns (fg_mask, crop_rect, cam_move) where:
          fg_mask   – cleaned binary mask (uint8)
          crop_rect – (x1,y1,x2,y2) padded bbox of the person, or None
          cam_move  – True when global camera motion was detected
                      (caller should reset MOG2 and clear the clip buffer)
        """
        H, W = bgr.shape[:2]
        total = H * W

        fg = self._bg_sub.apply(bgr)

        # ── Camera-motion guard ───────────────────────────────────────────
        # When the camera pans/zooms, almost every pixel changes and MOG2
        # marks >45 % of the frame as foreground.  That single-frame burst
        # is what the model reads as a violent fall motion (100 % confidence).
        # Detect it early — before morphological ops inflate the ratio further.
        raw_fg_ratio = np.count_nonzero(fg) / total
        if raw_fg_ratio > self._cam_motion_threshold:
            return fg, None, True          # signal camera motion to the caller

        # ── Morphological cleanup ─────────────────────────────────────────
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)  # close small gaps
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  k_open)   # remove noise dots

        contours, _ = cv2.findContours(
            fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return fg, None, False

        largest = max(contours, key=cv2.contourArea)
        area    = cv2.contourArea(largest)

        # ── Blob size validation ──────────────────────────────────────────
        # Too small → sensor noise; too large → residual camera-motion blob.
        min_area = total * 0.005   # at least 0.5 % of the frame
        max_area = total * 0.60    # at most 60 % of the frame
        if not (min_area <= area <= max_area):
            return fg, None, False

        x, y, w, h = cv2.boundingRect(largest)

        # ── Shape validation ──────────────────────────────────────────────
        # A person silhouette is roughly upright or compact (w/h < 4).
        # Very wide flat blobs are typically floor/table reflections.
        if h > 0 and (w / h) > 4.0:
            return fg, None, False

        # Pad the bounding box slightly so the model sees some context
        px, py = int(w * 0.2), int(h * 0.2)
        return fg, (
            max(0, x - px), max(0, y - py),
            min(W, x + w + px), min(H, y + h + py),
        ), False

    # ── Preprocessing ─────────────────────────────────────────────────────

    def _preprocess_frame(self, bgr: np.ndarray):
        fg_mask, rect, cam_move = self._segment_person(bgr)
        if rect is not None:
            x1, y1, x2, y2 = rect
            crop = bgr[y1:y2, x1:x2]
        else:
            crop = bgr
        rgb    = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = PREPROCESS(rgb)
        return tensor, fg_mask, rect, cam_move

    # ── Inference ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(self):
        clip      = torch.stack(list(self._buffer)).unsqueeze(0).to(self.device)
        logits    = self.model(clip)
        probs     = F.softmax(logits, dim=1)
        fall_prob = probs[0, 1].item()
        pred      = int(fall_prob >= self.threshold)
        return pred, fall_prob

    # ── Alert / signal ────────────────────────────────────────────────────

    def _send_alert(self, fall_prob: float, frame: np.ndarray):
        now = time.time()
        if now - self._last_alert_ts < self.alert_cooldown_s:
            return
        self._last_alert_ts = now
        ts = datetime.utcnow().isoformat() + "Z"

        # ── Save snapshot ──
        if self._debug_dir is not None:
            fname = self._debug_dir / "falls" / f"fall_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            cv2.imwrite(str(fname), frame)
            log.info(f"Snapshot saved: {fname}")

        # ── Console alert ──
        log.warning(f"")
        log.warning(f"  !!!!!  FALL DETECTED  confidence={fall_prob:.3f}  !!!!!")
        log.warning(f"")

        # ── .NET backend (skipped when BACKEND_URL is empty) ──
        if self.backend_url:
            payload = {
                "camera_id"  : self.camera_id,
                "timestamp"  : ts,
                "confidence" : round(fall_prob, 4),
                "event_type" : "FALL_DETECTED",
            }
            try:
                resp = requests.post(self.backend_url, json=payload, timeout=3)
                if resp.status_code == 200:
                    log.info(f"Backend alert sent — confidence={fall_prob:.3f}")
                else:
                    log.warning(f"Backend returned {resp.status_code}")
            except requests.exceptions.RequestException as exc:
                log.warning(f"Backend unreachable: {exc}")
        else:
            log.debug("Backend URL not set — skipping HTTP alert")

        # ── ESP32 WiFi light ──
        if self.arduino_url:
            try:
                requests.post(f"{self.arduino_url}/fall", timeout=2)
                log.info("ESP32 light ON (/fall)")
            except Exception as exc:
                log.error(f"ESP32 /fall failed: {exc}")

        # ── Arduino serial light ──
        if self._serial and self._serial.is_open:
            try:
                self._serial.write(b'1')
                log.info("Arduino light ON (serial)")
            except Exception as exc:
                log.error(f"Serial write failed: {exc}")

    # ── Public API ────────────────────────────────────────────────────────

    @staticmethod
    def _is_valid_frame(bgr: np.ndarray) -> bool:
        """
        Cause 3 fix: reject frames that are clearly corrupt.
        • Nearly black  → stream just started / RTMP key frame missing
        • Nearly white  → overexposed / encoder glitch
        Both confuse the segmentor and produce nonsense crops.
        """
        mean = float(bgr.mean())
        return 8.0 < mean < 247.0

    def process_frame(self, bgr: np.ndarray) -> dict:
        """Feed one BGR frame. Returns result dict."""
        self._frame_counter += 1

        result = {
            "is_fall"    : False,
            "confidence" : 0.0,
            "buffer_full": False,
            "warmup"     : self._frame_counter < self._warmup_frames,
            "warmup_pct" : min(100, int(self._frame_counter * 100 / self._warmup_frames)),
            "fg_mask"    : None,
            "crop_rect"  : None,
        }

        # Cause 3 fix: drop corrupt frames before they enter the buffer
        if not self._is_valid_frame(bgr):
            return result

        tensor, fg_mask, rect, cam_move = self._preprocess_frame(bgr)

        # After a MOG2 reset the background model is empty, so every frame looks
        # like 100 % foreground → would immediately retrigger cam_move → infinite
        # reset loop.  Silence cam_move for the first 30 frames after each reset
        # so MOG2 can silently learn the new background before detection resumes.
        if self._bg_warmup_remaining > 0:
            self._bg_warmup_remaining -= 1
            cam_move = False

        # Camera-motion guard: reset MOG2 and clip buffer so the model never
        # sees a clip that mixes pre- and post-camera-move frames.
        if cam_move:
            self._cam_move_streak += 1
            result["cam_move"] = True
            result["fg_mask"]  = fg_mask

            if self._cam_move_streak >= 2:
                # Two consecutive high-fg frames → confirmed real camera motion
                # (not just one corrupted H264 frame from a packet-loss burst).
                self._reset_bg_sub()
                self._buffer.clear()
                self._consecutive_count = 0
                result["cam_reset"] = True          # signals run_stream
                # Save one debug image at the moment motion is confirmed.
                if self._debug_dir and self._cam_move_streak == 2:
                    now = time.time()
                    if now - self._last_cam_move_save_ts >= self.alert_cooldown_s:
                        self._last_cam_move_save_ts = now
                        self._save_cam_move_debug(bgr, fg_mask)
                log.debug(f"Camera motion confirmed (streak {self._cam_move_streak})"
                          " — MOG2 reset, buffer cleared")
            else:
                # Single suspicious frame (likely H264 corruption): skip it but
                # keep the buffer intact so streaming continues.
                log.debug("Camera motion candidate (1/2) — frame skipped, buffer preserved")
            return result
        else:
            self._cam_move_streak = 0

        # Only buffer frames where MOG2 found a person-like blob.
        # When rect is None the code would fall back to the full frame, but the
        # model was trained on cropped person silhouettes — a full background
        # frame looks like a fall to it and causes continuous false positives.
        if rect is None:
            result["fg_mask"] = fg_mask
            return result

        self._buffer.append(tensor)
        result["fg_mask"]   = fg_mask
        result["crop_rect"] = rect

        # Cause 1 fix: skip inference during background-model warmup
        if result["warmup"]:
            return result

        if len(self._buffer) == FRAMES_PER_CLIP:
            result["buffer_full"] = True
            pred, prob = self._run_inference()
            result["confidence"] = prob

            # Cause 2 fix: require N consecutive fall clips before alerting
            if pred == 1:
                self._consecutive_count += 1
                if self._consecutive_count >= self._consecutive_required:
                    result["is_fall"]   = True
                    self._fall_until_ts = time.time() + _FALL_OVERLAY_S
                    self._send_alert(prob, bgr)
            else:
                # Near-miss: high confidence but not yet a confirmed fall
                if (self._debug_dir and
                        prob >= self._near_miss_threshold and
                        time.time() - self._last_near_miss_ts >= self.alert_cooldown_s):
                    self._last_near_miss_ts = time.time()
                    self._save_near_miss_debug(bgr, fg_mask, rect, prob)
                self._consecutive_count = 0   # reset streak on any non-fall

            if self._debug_dir and self._frame_counter % _DEBUG_SAVE_EVERY == 0:
                self._save_seg_debug(bgr, fg_mask, rect,
                                     "FALL" if pred == 1 else f"OK {prob:.2f}")

        return result

    def _save_seg_debug(self, bgr, mask, rect, label):
        """3-panel debug image: Original | FG Mask | Annotated overlay."""
        H, W = bgr.shape[:2]
        pw, ph = min(W, 480), min(H, 270)

        # Panel 1 – original with bbox
        orig = bgr.copy()
        if rect:
            x1, y1, x2, y2 = rect
            cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Panel 2 – green FG mask
        mask_vis = np.zeros_like(bgr)
        if mask is not None:
            mask_vis[:, :, 1] = mask

        # Panel 3 – blended overlay + label
        overlay = bgr.copy()
        if mask is not None:
            g = np.zeros_like(overlay); g[:, :, 1] = mask
            overlay = cv2.addWeighted(overlay, 0.7, g, 0.3, 0)
        if rect:
            x1, y1, x2, y2 = rect
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
        color = (0, 0, 255) if "FALL" in label else (0, 200, 0)
        cv2.putText(overlay, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        p1 = cv2.resize(orig,     (pw, ph))
        p2 = cv2.resize(mask_vis, (pw, ph))
        p3 = cv2.resize(overlay,  (pw, ph))
        for img, txt in [(p1, "Original"), (p2, "FG Mask"), (p3, "Annotated")]:
            cv2.putText(img, txt, (6, ph - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        panel = np.hstack([p1, p2, p3])
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path  = self._debug_dir / f"seg_{ts}.jpg"
        cv2.imwrite(str(path), panel)

    def _save_cam_move_debug(self, bgr, fg_mask):
        """3-panel debug image saved whenever camera motion is detected."""
        if not self._debug_dir:
            return
        H, W = bgr.shape[:2]
        pw, ph = min(W, 480), min(H, 270)

        # Panel 1 – original
        orig = bgr.copy()

        # Panel 2 – raw red FG mask (shows why motion was flagged)
        mask_vis = np.zeros_like(bgr)
        if fg_mask is not None:
            mask_vis[:, :, 2] = fg_mask     # red channel

        # Panel 3 – red tint overlay + annotation
        overlay = bgr.copy()
        if fg_mask is not None:
            red = np.zeros_like(overlay)
            red[:, :, 2] = fg_mask
            overlay = cv2.addWeighted(overlay, 0.55, red, 0.45, 0)
        cv2.putText(overlay, "CAMERA MOTION DETECTED", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
        if fg_mask is not None:
            ratio = np.count_nonzero(fg_mask) / (H * W)
            cv2.putText(overlay, f"fg ratio: {ratio:.0%}  (thresh {self._cam_motion_threshold:.0%})",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2, cv2.LINE_AA)

        p1 = cv2.resize(orig,     (pw, ph))
        p2 = cv2.resize(mask_vis, (pw, ph))
        p3 = cv2.resize(overlay,  (pw, ph))
        for img, txt in [(p1, "Original"), (p2, "FG Mask (raw)"), (p3, "Camera Motion")]:
            cv2.putText(img, txt, (6, ph - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        panel = np.hstack([p1, p2, p3])
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path  = self._debug_dir / "cam_move" / f"cam_move_{ts}.jpg"
        cv2.imwrite(str(path), panel)
        log.debug(f"Camera motion debug saved: {path.name}")

    def _save_near_miss_debug(self, bgr, fg_mask, rect, prob):
        """3-panel debug image for high-confidence clips that fell below threshold."""
        H, W = bgr.shape[:2]
        pw, ph = min(W, 480), min(H, 270)

        # Panel 1 – original with bbox
        orig = bgr.copy()
        if rect:
            x1, y1, x2, y2 = rect
            cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Panel 2 – green FG mask
        mask_vis = np.zeros_like(bgr)
        if fg_mask is not None:
            mask_vis[:, :, 1] = fg_mask

        # Panel 3 – overlay + near-miss label
        overlay = bgr.copy()
        if fg_mask is not None:
            g = np.zeros_like(overlay); g[:, :, 1] = fg_mask
            overlay = cv2.addWeighted(overlay, 0.7, g, 0.3, 0)
        if rect:
            x1, y1, x2, y2 = rect
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(overlay, f"NEAR MISS  {prob:.1%}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2, cv2.LINE_AA)

        p1 = cv2.resize(orig,     (pw, ph))
        p2 = cv2.resize(mask_vis, (pw, ph))
        p3 = cv2.resize(overlay,  (pw, ph))
        for img, txt in [(p1, "Original"), (p2, "FG Mask"), (p3, "Near Miss")]:
            cv2.putText(img, txt, (6, ph - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        panel = np.hstack([p1, p2, p3])
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path  = self._debug_dir / "near_miss" / f"near_miss_{ts}.jpg"
        cv2.imwrite(str(path), panel)
        log.info(f"Near-miss saved: {path.name}  conf={prob:.1%}")

    # ── Stream loop ───────────────────────────────────────────────────────

    def run_stream(self, source):
        """
        Open video source and run detection loop.

        Parameters
        ----------
        source : int | str
            Webcam index, RTMP URL, RTSP URL, HTTP MJPEG URL, or file path.
        """
        src_label = (f"webcam:{source}" if isinstance(source, int)
                     else str(source))
        if self._preview:
            with self._preview._lock:
                self._preview._status["source"] = src_label

        # Keep trying to open the stream (OBS may not be streaming yet).
        # _open_capture has a 7-second hard timeout so this loop never hangs.
        # The placeholder frame is updated each attempt so the browser clock ticks.
        cap     = None
        attempt = 0
        while True:
            attempt += 1
            log.info(f"Connecting to {src_label} (attempt {attempt}, timeout 7 s)...")
            if self._preview:
                self._preview.push_placeholder(
                    f"Connecting... attempt {attempt}  |  {src_label}"
                )
            cap = _open_capture(source, timeout_s=7.0)
            if cap is not None:
                break
            log.warning(
                "Stream not ready — make sure OBS is streaming via WHiP to "
                "http://localhost:8889/live/whip  (OBS 30+: Settings → Stream → Service: WHIP).  Retrying in 3 s..."
            )
            time.sleep(3)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        log.info(f"Stream open — source fps={fps:.1f}  processing at ~8 fps via grab thread")

        # ── Background grab thread ─────────────────────────────────────────
        # Continuously drains the RTSP buffer so mediamtx never discards
        # frames due to "reader is too slow".  The inference loop reads the
        # latest frame at its own (slower) pace without blocking on cap.read().
        _lock    = threading.Lock()
        _latest  = [None]   # most-recent decoded BGR frame
        _failed  = [False]  # True when cap.read() returns ok=False
        _running = [True]   # set to False to stop the thread

        def _start_grab(c):
            _latest[0] = None
            _failed[0] = False
            _running[0] = True
            def _worker(cap=c):
                # Time-based dead-stream detection instead of counting bad frames.
                # A 300-packet WebRTC burst can stall the H264 decoder for several
                # seconds (many consecutive False returns) — that is not a dead
                # stream.  We only reconnect if NO good frame has been received
                # for 10 consecutive seconds.
                last_ok_ts = time.monotonic()
                while _running[0]:
                    ok, fr = cap.read()
                    if ok:
                        last_ok_ts = time.monotonic()
                        with _lock:
                            _latest[0] = fr
                    else:
                        if time.monotonic() - last_ok_ts > 10.0:
                            with _lock:
                                _failed[0] = True
                            return
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            return t

        grab_t = _start_grab(cap)
        prev_gray_mean: float | None = None
        _TARGET_FPS    = 8
        _last_proc_t   = 0.0
        _post_flush_skip = 0  # suppress inference for N clips after a scene jump

        try:
            while True:
                # Rate-limit processing to ~8 fps so CPU stays manageable
                now  = time.monotonic()
                wait = (1.0 / _TARGET_FPS) - (now - _last_proc_t)
                if wait > 0:
                    time.sleep(wait)
                _last_proc_t = time.monotonic()

                with _lock:
                    failed = _failed[0]
                    frame  = _latest[0]

                if failed:
                    log.warning("Frame read failed — reconnecting (7 s timeout per attempt)...")
                    _running[0] = False
                    grab_t.join(timeout=2)
                    cap.release()
                    if self._preview:
                        self._preview.push_placeholder("Stream lost — reconnecting...")
                    while True:
                        time.sleep(3)
                        cap = _open_capture(source, timeout_s=7.0)
                        if cap is not None:
                            log.info("Reconnected.")
                            break
                        log.warning("Still waiting for stream...")
                    grab_t = _start_grab(cap)
                    self._reset_bg_sub()
                    prev_gray_mean   = None
                    _post_flush_skip = 3  # let MOG2 warm up after reconnect
                    continue

                if frame is None:
                    time.sleep(0.05)
                    continue

                # Discontinuity check — sudden brightness shift from H264
                # corruption or a real scene change.  We no longer clear the
                # buffer here: the pre-jump frames are still valid, and the
                # corrupted frame itself will be caught by the cam_move streak
                # check in process_frame.  We only suppress inference for a
                # few clips to prevent false falls.
                gray_mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
                if prev_gray_mean is not None and abs(gray_mean - prev_gray_mean) > 50:
                    _post_flush_skip = max(_post_flush_skip, 3)
                    log.debug(
                        f"Scene jump (Δmean={abs(gray_mean - prev_gray_mean):.1f})"
                        " — suppressing next 3 clips (buffer preserved)"
                    )
                prev_gray_mean = gray_mean

                result = self.process_frame(frame)

                # Propagate confirmed camera-motion reset → extend skip window.
                # cam_move alone (streak < 2) is just a skipped frame; only
                # cam_reset (streak >= 2, buffer actually cleared) extends the
                # skip so MOG2 has time to re-stabilise.
                if result.get("cam_reset"):
                    _post_flush_skip = max(_post_flush_skip, 4)

                # Suppress fall inference for N clips after a discontinuity
                if _post_flush_skip > 0 and result.get("buffer_full"):
                    _post_flush_skip -= 1
                    result["is_fall"]    = False
                    result["confidence"] = 0.0

                # ── Build annotated frame ──────────────────────────────────
                annotated = _annotate_frame(
                    frame, result,
                    show_seg             = self.show_segmentation,
                    fall_until_ts        = self._fall_until_ts,
                    source_label         = src_label,
                    consecutive_count    = self._consecutive_count,
                    consecutive_required = self._consecutive_required,
                )

                # ── Push to MJPEG preview server ───────────────────────────
                if self._preview:
                    self._preview.push(annotated, {
                        "is_fall"    : result["is_fall"],
                        "confidence" : result.get("confidence", 0.0),
                        "last_fall"  : (
                            datetime.utcnow().isoformat()
                            if result["is_fall"] else
                            self._preview._status.get("last_fall")
                        ),
                    })

                # ── Local window (when not headless) ──────────────────────
                if not self.headless:
                    cv2.imshow("Fall Detector", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            _running[0] = False
            grab_t.join(timeout=2)
            cap.release()
            if not self.headless:
                cv2.destroyAllWindows()
            if self._serial and self._serial.is_open:
                self._serial.write(b'0')
                self._serial.close()
            log.info("Stream closed.")


# ── CLI ───────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Real-time fall detection")

    p.add_argument("--source",
        default=os.environ.get("SOURCE", "rtsp://mediamtx:8554/live"),
        help="Stream source: RTMP URL, RTSP URL, webcam index, or HTTP MJPEG URL")
    p.add_argument("--model",
        default=os.environ.get("MODEL", "outputs/fall_detector_optimized.pt"))
    p.add_argument("--backend",
        default=os.environ.get("BACKEND_URL",
                               "http://localhost:5000/api/fall-alert"))
    p.add_argument("--threshold", type=float,
        default=float(os.environ.get("THRESHOLD", "0.97")))
    p.add_argument("--camera-id",
        default=os.environ.get("CAMERA_ID", "cam-01"))
    p.add_argument("--cooldown", type=float,
        default=float(os.environ.get("COOLDOWN", "5.0")))
    p.add_argument("--serial-port",
        default=os.environ.get("SERIAL_PORT"))
    p.add_argument("--serial-baud", type=int,
        default=int(os.environ.get("SERIAL_BAUD", "9600")))
    p.add_argument("--arduino-url",
        default=os.environ.get("ARDUINO_URL"))
    p.add_argument("--headless", action="store_true",
        default=os.environ.get("HEADLESS", "").lower() in ("1","true","yes"))
    p.add_argument("--show-segmentation", action="store_true",
        default=os.environ.get("SHOW_SEGMENTATION","").lower() in ("1","true","yes"))
    p.add_argument("--debug-frames-dir",
        default=os.environ.get("DEBUG_FRAMES_DIR"))
    p.add_argument("--preview-port", type=int,
        default=int(os.environ.get("PREVIEW_PORT", "9090")),
        help="Port for the MJPEG preview server (0 = disabled)")
    p.add_argument("--warmup-frames", type=int,
        default=int(os.environ.get("WARMUP_FRAMES", "200")),
        help="Frames to skip before inference starts (MOG2 background warmup)")
    p.add_argument("--consecutive-falls", type=int,
        default=int(os.environ.get("CONSECUTIVE_FALLS", "3")),
        help="Number of consecutive fall clips required before an alert fires")
    p.add_argument("--cam-motion-threshold", type=float,
        default=float(os.environ.get("CAM_MOTION_THRESHOLD", "0.55")),
        help="Foreground-pixel ratio above which a frame is flagged as camera motion (default 0.55)")
    p.add_argument("--near-miss-threshold", type=float,
        default=float(os.environ.get("NEAR_MISS_THRESHOLD", "0.65")),
        help="Fall confidence above which non-fall clips are saved as near-miss debug frames (default 0.65)")

    args = p.parse_args()
    source = int(args.source) if str(args.source).isdigit() else args.source

    log.info(f"Source:       {source}")
    log.info(f"Model:        {args.model}")
    log.info(f"Threshold:    {args.threshold}")
    log.info(f"Arduino URL:  {args.arduino_url or 'not set'}")
    log.info(f"Serial port:  {args.serial_port or 'not set'}")
    log.info(f"Preview port: {args.preview_port}")

    detector = FallDetector(
        model_path        = args.model,
        backend_url       = args.backend,
        threshold         = args.threshold,
        camera_id         = args.camera_id,
        alert_cooldown_s  = args.cooldown,
        serial_port       = args.serial_port,
        serial_baud       = args.serial_baud,
        arduino_url       = args.arduino_url,
        headless          = args.headless,
        show_segmentation = args.show_segmentation,
        debug_frames_dir  = args.debug_frames_dir,
        preview_port      = args.preview_port,
        warmup_frames        = args.warmup_frames,
        consecutive_falls    = args.consecutive_falls,
        cam_motion_threshold = args.cam_motion_threshold,
        near_miss_threshold  = args.near_miss_threshold,
    )
    detector.run_stream(source)


if __name__ == "__main__":
    main()
