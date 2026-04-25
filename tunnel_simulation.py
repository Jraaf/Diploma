"""
Train Tunnel Fall Detection Simulation
======================================
Uses PyBullet physics + OpenCV to simulate a CCTV camera feed inside a metro tunnel.
Light bulbs along the ceiling activate automatically when a person falls onto the tracks.

Requirements:
    pip install pybullet opencv-python numpy pybullet_data
    (needs Python 3.10–3.12 on Windows, or MSVC build tools for Python 3.13)

Output:
    tunnel_simulation.mp4  –  recorded camera feed
    Live window            –  "Tunnel CCTV Feed" (press Q to quit early)
"""

import pybullet as p
import pybullet_data
import numpy as np
import cv2
import time

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
TUNNEL_LENGTH  = 32.0   # metres along X axis
TUNNEL_WIDTH   = 5.2    # metres along Y axis
TUNNEL_HEIGHT  = 4.6    # metres along Z axis
NUM_LIGHTS     = 13     # ceiling bulbs evenly spaced

CAMERA_W, CAMERA_H = 1280, 720
FPS              = 30
DURATION_SEC     = 14   # total simulation length

# Physics
PHYSICS_HZ       = 480          # simulation steps per second
SUBSTEPS         = PHYSICS_HZ // FPS   # steps per rendered frame

# Person
PERSON_RADIUS    = 0.22         # capsule radius (m)
PERSON_CYL_H     = 0.65         # cylinder part height (m)
PERSON_MASS      = 75.0         # kg
PERSON_TOTAL_H   = PERSON_CYL_H + 2 * PERSON_RADIUS  # ≈ 1.09 m
PERSON_START_Z   = PERSON_TOTAL_H / 2 + 0.02

# Detection / lighting
FALL_Z_THRESH    = 0.40         # centre-of-mass Z below this → fallen
LIGHT_RADIUS     = 7.5          # metres: lights within this range of fall activate
TRIP_FRAME       = int(FPS * 3.0)  # video frame at which the person trips (3 s)


# ──────────────────────────────────────────────────────────────────────────────
# Simulation class
# ──────────────────────────────────────────────────────────────────────────────
class TunnelSim:
    def __init__(self):
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / PHYSICS_HZ)

        # light state
        self.bulb_ids      = []
        self.glow_ids      = []
        self.light_pos_x   = []   # X position of each light
        self.light_on      = []

        self.person_id     = None
        self.fallen        = False
        self.fall_pos      = None
        self.vid_frame     = 0    # video frame counter

        self._build_tunnel()
        self._add_lights()
        self._add_person()

    # ── scene construction ────────────────────────────────────────────────────

    def _box(self, half, pos, color, mass=0, orn=(0, 0, 0, 1)):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
        return p.createMultiBody(mass, col, vis, pos, orn)

    def _build_tunnel(self):
        wall  = [0.32, 0.32, 0.34, 1.0]   # dark concrete grey
        floor = [0.18, 0.18, 0.20, 1.0]   # slightly darker
        beam  = [0.28, 0.28, 0.30, 1.0]

        L, W, H = TUNNEL_LENGTH, TUNNEL_WIDTH, TUNNEL_HEIGHT
        hl = L / 2

        # Floor
        self._box([hl, W / 2, 0.12], [0, 0, -0.12], floor)
        # Ceiling
        self._box([hl, W / 2, 0.12], [0, 0, H + 0.12], wall)
        # Left wall
        self._box([hl, 0.12, H / 2], [0, -W / 2, H / 2], wall)
        # Right wall
        self._box([hl, 0.12, H / 2], [0,  W / 2, H / 2], wall)
        # Far end wall
        self._box([0.12, W / 2, H / 2], [hl, 0, H / 2], [0.20, 0.20, 0.22, 1.0])

        # Arch ribs every 4 m
        for x in range(int(-hl), int(hl) + 1, 4):
            self._box([0.08, W / 2 + 0.08, 0.08], [x, 0, H - 0.08], beam)
            self._box([0.08, 0.08, H / 2],         [x, -W / 2, H / 2], beam)
            self._box([0.08, 0.08, H / 2],         [x,  W / 2, H / 2], beam)

        # Railway rails
        for y in (-0.75, 0.75):
            self._box([hl, 0.055, 0.055], [0, y, 0.055], [0.55, 0.55, 0.58, 1.0])

        # Sleepers (ties) every 1.5 m
        for xi in range(int(-hl), int(hl), 2):
            self._box([0.08, 1.0, 0.04], [xi + 0.6, 0, 0.025], [0.38, 0.28, 0.18, 1.0])

    def _add_lights(self):
        """Create NUM_LIGHTS ceiling-mounted bulbs.  Off by default (dark grey)."""
        margin  = 2.5
        spacing = (TUNNEL_LENGTH - 2 * margin) / max(NUM_LIGHTS - 1, 1)

        for i in range(NUM_LIGHTS):
            x   = -TUNNEL_LENGTH / 2 + margin + spacing * i
            pos = [x, 0.0, TUNNEL_HEIGHT - 0.18]

            # Mounting bracket (box)
            hv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.11, 0.11, 0.07],
                                     rgbaColor=[0.40, 0.40, 0.42, 1.0])
            p.createMultiBody(0, -1, hv, [x, 0, TUNNEL_HEIGHT - 0.07])

            # Bulb sphere – dim when off
            bv = p.createVisualShape(p.GEOM_SPHERE, radius=0.09,
                                     rgbaColor=[0.07, 0.06, 0.04, 1.0])
            bulb_id = p.createMultiBody(0, -1, bv, pos)

            # Glow halo – invisible when off
            gv = p.createVisualShape(p.GEOM_SPHERE, radius=0.45,
                                     rgbaColor=[0.0, 0.0, 0.0, 0.0])
            glow_id = p.createMultiBody(0, -1, gv, pos)

            self.bulb_ids.append(bulb_id)
            self.glow_ids.append(glow_id)
            self.light_pos_x.append(x)
            self.light_on.append(False)

    def _add_person(self):
        """Blue capsule representing a standing person."""
        col = p.createCollisionShape(p.GEOM_CAPSULE,
                                     radius=PERSON_RADIUS, height=PERSON_CYL_H)
        vis = p.createVisualShape(p.GEOM_CAPSULE, radius=PERSON_RADIUS,
                                  length=PERSON_CYL_H,
                                  rgbaColor=[0.22, 0.42, 0.82, 1.0])

        start_x = -TUNNEL_LENGTH / 2 + 3.0
        self.person_id = p.createMultiBody(
            baseMass=PERSON_MASS,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[start_x, 0.0, PERSON_START_Z],
        )
        # Walk forward along the tunnel
        p.resetBaseVelocity(self.person_id, linearVelocity=[2.2, 0.0, 0.0])

    # ── per-frame update ──────────────────────────────────────────────────────

    def step(self):
        """Advance physics one video frame (SUBSTEPS physics ticks)."""
        for _ in range(SUBSTEPS):
            p.stepSimulation()
        self.vid_frame += 1

        # Trip: reset velocity to tumble forward
        if self.vid_frame == TRIP_FRAME:
            p.resetBaseVelocity(
                self.person_id,
                linearVelocity=[1.0, 0.3, -1.5],
                angularVelocity=[0.0, 6.0, 0.5],   # pitch forward fast
            )

        # Fall detection
        if not self.fallen:
            pos, _ = p.getBasePositionAndOrientation(self.person_id)
            if pos[2] < FALL_Z_THRESH:
                self.fallen   = True
                self.fall_pos = pos
                self._activate_nearby_lights(pos[0])
                print(f"  [FALL] x={pos[0]:.2f} m  frame={self.vid_frame}")

        if self.fallen:
            self._update_light_visuals()

    def _activate_nearby_lights(self, fall_x: float):
        for i, lx in enumerate(self.light_pos_x):
            if abs(lx - fall_x) <= LIGHT_RADIUS:
                self.light_on[i] = True

    def _update_light_visuals(self):
        for i, on in enumerate(self.light_on):
            if on:
                # Bulb: bright warm-white / yellow
                p.changeVisualShape(self.bulb_ids[i], -1,
                                    rgbaColor=[1.0, 0.96, 0.70, 1.0])
                # Halo: soft yellow glow
                p.changeVisualShape(self.glow_ids[i], -1,
                                    rgbaColor=[1.0, 0.90, 0.40, 0.22])

    # ── rendering ─────────────────────────────────────────────────────────────

    def get_frame(self, eye, target) -> np.ndarray:
        """Return BGR image from a virtual camera."""
        view = p.computeViewMatrix(eye, target, [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(
            fov=72, aspect=CAMERA_W / CAMERA_H, nearVal=0.1, farVal=200)
        _, _, rgba, _, _ = p.getCameraImage(
            CAMERA_W, CAMERA_H,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER,
            flags=p.ER_NO_SEGMENTATION_MASK,
        )
        arr = np.array(rgba, dtype=np.uint8).reshape(CAMERA_H, CAMERA_W, 4)
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)

    def person_pos(self) -> list:
        pos, _ = p.getBasePositionAndOrientation(self.person_id)
        return list(pos)

    def close(self):
        p.disconnect()


# ──────────────────────────────────────────────────────────────────────────────
# HUD overlay
# ──────────────────────────────────────────────────────────────────────────────
def draw_hud(img: np.ndarray, fallen: bool, fall_pos,
             frame: int, total: int) -> np.ndarray:
    h, w = img.shape[:2]
    overlay = img.copy()

    # ── top bar ──
    cv2.rectangle(overlay, (0, 0), (w, 58), (8, 8, 12), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(img, "METRO TUNNEL SAFETY SYSTEM  |  CAM-01",
                (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (185, 185, 200), 2)
    ts = time.strftime("%H:%M:%S")
    cv2.putText(img, ts, (w - 130, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (150, 150, 160), 1)

    if fallen:
        # ── flashing red border ──
        if (frame // 7) % 2 == 0:
            cv2.rectangle(img, (4, 4), (w - 4, h - 4), (20, 20, 240), 5)

        # ── alert bar at bottom ──
        bar = img.copy()
        cv2.rectangle(bar, (0, h - 72), (w, h), (18, 8, 150), -1)
        cv2.addWeighted(bar, 0.82, img, 0.18, 0, img)

        cv2.putText(img,
                    "!! ALERT: PERSON FALLEN  –  EMERGENCY LIGHTING ACTIVATED !!",
                    (16, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (40, 60, 255), 2)
        if fall_pos:
            info = (f"Incident location:  X = {fall_pos[0]:+.1f} m   "
                    f"Y = {fall_pos[1]:+.1f} m   "
                    f"Z = {fall_pos[2]:.2f} m")
            cv2.putText(img, info, (16, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (170, 185, 255), 1)
    else:
        cv2.putText(img, "STATUS: CLEAR", (w - 220, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 220, 80), 2)

    # ── recording dot ──
    if (frame // 15) % 2 == 0:
        cv2.circle(img, (w - 28, 62), 8, (0, 0, 220), -1)
    cv2.putText(img, "REC", (w - 60, 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 210), 1)

    # ── light indicator row ──
    cv2.putText(img, "LIGHTS:", (16, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 140, 155), 1)

    # ── progress bar ──
    pw = int(w * frame / max(total, 1))
    cv2.rectangle(img, (0, h - 4), (pw, h), (80, 140, 255), -1)

    return img


def draw_light_indicators(img: np.ndarray, light_on: list) -> np.ndarray:
    """Small row of dots at top-left showing which lights are active."""
    h, w = img.shape[:2]
    n    = len(light_on)
    dot_r = 6
    gap   = 18
    x0    = 90
    y0    = 66
    for i, on in enumerate(light_on):
        cx = x0 + i * gap
        if cx + dot_r > w - 10:
            break
        color = (60, 220, 255) if on else (50, 50, 55)
        cv2.circle(img, (cx, y0), dot_r, color, -1)
    return img


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def _try_show(win: str, img: np.ndarray) -> bool:
    """Display frame if OpenCV GUI is available.  Returns True if 'Q' was pressed."""
    try:
        cv2.imshow(win, img)
        return (cv2.waitKey(1) & 0xFF) == ord("q")
    except cv2.error:
        return False


def main():
    print("=" * 58)
    print("  Train Tunnel Fall Detection – PyBullet Simulation")
    print("=" * 58)

    sim          = TunnelSim()
    total_frames = FPS * DURATION_SEC

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter("tunnel_simulation.mp4", fourcc, FPS,
                             (CAMERA_W, CAMERA_H))

    print(f"\n  Duration : {DURATION_SEC} s  |  {FPS} fps  |  {total_frames} frames")
    print(f"  Lights   : {NUM_LIGHTS}  |  Trip at frame {TRIP_FRAME} ({TRIP_FRAME/FPS:.1f} s)")

    # Try to open a live preview window (silently skipped if GUI is unavailable)
    gui_available = False
    win = "Tunnel CCTV Feed"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 540)
        gui_available = True
        print("  Live preview: enabled (press Q to quit early)")
    except cv2.error:
        print("  Live preview: disabled (headless OpenCV – video will still be saved)")
    print()

    t0 = time.time()

    for f in range(total_frames):
        sim.step()
        ppos = sim.person_pos()

        # Camera: chase from behind-left and slightly above
        cam_x   = max(-TUNNEL_LENGTH / 2 + 1.0, ppos[0] - 7.5)
        cam_eye = [cam_x, -2.2, 2.9]
        # Look toward the person (clamp target z so we don't aim into floor)
        target  = [ppos[0] + 2.0, 0.0, max(0.25, ppos[2])]

        frame_img = sim.get_frame(cam_eye, target)
        frame_img = draw_hud(frame_img, sim.fallen, sim.fall_pos, f, total_frames)
        frame_img = draw_light_indicators(frame_img, sim.light_on)

        out.write(frame_img)

        if gui_available and _try_show(win, frame_img):
            print("  Stopped by user.")
            break

        # Progress log every 3 s
        if f % (FPS * 3) == 0:
            pct = 100 * f / total_frames
            print(f"  {pct:4.0f}%  frame {f:4d}/{total_frames}"
                  f"  fallen={sim.fallen}"
                  f"  elapsed={time.time() - t0:.1f}s")

    out.release()
    if gui_available:
        cv2.destroyAllWindows()
    sim.close()

    elapsed = time.time() - t0
    print(f"\n  Finished in {elapsed:.1f} s")
    print("  Output saved to: tunnel_simulation.mp4")


if __name__ == "__main__":
    main()
