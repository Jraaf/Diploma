@echo off
REM ─────────────────────────────────────────────────────────────────────────
REM  start.bat  —  Windows launcher for the fall-detection system
REM
REM  Use this script when Docker Desktop cannot access the webcam directly
REM  (i.e. the 'webcam' container fails to open /dev/video0).
REM
REM  What it does:
REM   1. Starts webcam_streamer.py on the HOST (native Python, full webcam access)
REM      → MJPEG stream available at http://localhost:8080/stream
REM   2. Updates .env so fall-detector reads from host.docker.internal:8080
REM   3. Runs docker compose up (only the fall-detector service, no webcam container)
REM
REM  Prerequisites:
REM   - Python 3.x with opencv-python installed:  pip install opencv-python
REM   - Docker Desktop running
REM ─────────────────────────────────────────────────────────────────────────

setlocal

REM ── Check Python ──────────────────────────────────────────────────────────
where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3 and add it to PATH.
    pause & exit /b 1
)

REM ── Check opencv-python on the host ──────────────────────────────────────
python -c "import cv2" >nul 2>&1
if errorlevel 1 (
    echo Installing opencv-python on host...
    pip install opencv-python
)

REM ── Start webcam streamer in the background ───────────────────────────────
echo Starting webcam streamer on host at http://localhost:8080/stream ...
start "Webcam Streamer" /MIN python webcam_streamer.py

REM Wait a couple of seconds for it to open the webcam
timeout /t 4 /nobreak >nul

REM ── Launch docker compose (fall-detector only, no webcam service) ─────────
REM  Override SOURCE so the container reads from the host streamer.
echo Starting fall-detector container...
set SOURCE=http://host.docker.internal:8080/stream
docker compose up --build --scale webcam=0

REM ── Cleanup: kill the webcam streamer when compose exits ──────────────────
echo Stopping webcam streamer...
taskkill /FI "WINDOWTITLE eq Webcam Streamer" /F >nul 2>&1

endlocal
