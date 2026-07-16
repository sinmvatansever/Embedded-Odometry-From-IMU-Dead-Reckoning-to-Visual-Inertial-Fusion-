#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import time
import threading
import argparse
import os
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import serial
from flask import Flask, Response, jsonify

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================
# CONFIG
# =========================================================
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000

# ---------- VO ----------
PIXELS_PER_METER_X = 160
PIXELS_PER_METER_Y = 405

VO_EMA_ALPHA = 0.30
VO_YAW_ALPHA = 0.15

VO_MIN_TRACKS = 30
VO_MIN_INLIERS = 25
VO_MIN_RATIO = 0.50

LATERAL_SUPPRESS = 0.05

# ---------- IMU ----------
SERIAL_PORT = "/dev/ttyACM0"
BAUD_RATE = 115200
CALIBRATION_SAMPLES = 300
GRAVITY = 9.81

ACCEL_LJ_DIVISOR = 16.0
ACCEL_SCALE = (0.001 * GRAVITY) / ACCEL_LJ_DIVISOR
GYRO_SCALE = 0.00875
MAG_SCALE = 0.0015

ALPHA_ACCEL = 0.25
ALPHA_GYRO = 0.35
ALPHA_MAG = 0.15

CF_ALPHA_RP = 0.98
YAW_MAG_CORRECTION = 0.003

ACCEL_DEADBAND = 0.03
GYRO_DEADBAND = 0.20
STATIONARY_LINACC_TOL = 0.10
STATIONARY_GYRO_TOL = 0.80
STATIONARY_COUNT_ON = 6
STATIONARY_COUNT_OFF = 2
MAX_DT = 0.2

KF_ACCEL_NOISE = 0.35
KF_VEL_MEAS_NOISE = 0.01

# ---------- FUSION ----------
FUSION_IMU_YAW_WEIGHT = 0.10
FUSION_IMU_POS_WEIGHT = 0.15

# ---------- DRAWING ----------
MAP_SCALE = 300
MAP_SIZE = 500

# ---------- OUTPUT ----------
RESULTS_DIR = "vio_results"

# =========================================================
# GLOBAL SHARED STATE
# =========================================================
state_lock = threading.Lock()
stop_event = threading.Event()

shared = {
    "imu_frame": None,
    "vo_frame": None,
    "fused_frame": None,

    "imu_result": None,
    "vo_result": None,
    "fused_result": None,

    "imu_ok": False,
    "vo_ok": False,
    "fusion_ok": False,

    "imu_noise": None,
}

# =========================================================
# FLASK
# =========================================================
app = Flask(__name__)


@app.route("/")
def index():
    return """
    <html>
    <head>
        <title>VIO Debug</title>
        <meta http-equiv="refresh" content="2">
        <style>
            body {
                background:#111; color:#eee; font-family:Arial, sans-serif; margin:20px;
            }
            .row {
                display:flex; flex-wrap:wrap; gap:20px;
            }
            .card {
                background:#1d1d1d; padding:12px; border-radius:12px; box-shadow:0 0 10px rgba(0,0,0,.35);
            }
            img {
                max-width:100%; border-radius:8px; border:1px solid #333;
            }
            h2, h3 {
                margin-top:0;
            }
            .mono {
                font-family:monospace; color:#9fe;
            }
        </style>
    </head>
    <body>
        <h2>IMU + VO + IMU+VO Debug</h2>
        <div class="mono">
            Status JSON: <a href="/status" style="color:#8cf;">/status</a>
        </div>
        <br>

        <div class="row">
            <div class="card">
                <h3>IMU</h3>
                <img src="/video_feed/imu" width="700">
            </div>

            <div class="card">
                <h3>VO</h3>
                <img src="/video_feed/vo" width="1200">
            </div>

            <div class="card">
                <h3>IMU + VO Fusion</h3>
                <img src="/video_feed/fused" width="700">
            </div>
        </div>
    </body>
    </html>
    """


@app.route("/status")
def status():
    with state_lock:
        imu = shared["imu_result"]
        vo = shared["vo_result"]
        fused = shared["fused_result"]

    def pack_pose(d):
        if d is None:
            return None
        return {
            "x": round(d.get("x", 0.0), 4),
            "y": round(d.get("y", 0.0), 4),
            "yaw_deg": round(math.degrees(d.get("yaw", 0.0)), 3) if "yaw" in d else round(d.get("yaw_deg", 0.0), 3),
        }

    return jsonify({
        "imu_ok": shared["imu_ok"],
        "vo_ok": shared["vo_ok"],
        "fusion_ok": shared["fusion_ok"],
        "imu": pack_pose(imu),
        "vo": pack_pose(vo),
        "fused": pack_pose(fused),
    })


def mjpeg_stream(key):
    while not stop_event.is_set():
        with state_lock:
            frame = shared[key].copy() if shared[key] is not None else None

        if frame is None:
            time.sleep(0.03)
            continue

        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            time.sleep(0.03)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() + b"\r\n"
        )


@app.route("/video_feed/<kind>")
def video_feed(kind):
    if kind not in ("imu", "vo", "fused"):
        return "invalid stream", 404
    return Response(
        mjpeg_stream(f"{kind}_frame"),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# =========================================================
# HELPERS
# =========================================================
def wrap_angle_rad(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def ema(alpha, new_val, prev_val):
    return alpha * new_val + (1.0 - alpha) * prev_val


def blend_angle(pred_angle, abs_angle, w):
    err = wrap_angle_rad(abs_angle - pred_angle)
    return wrap_angle_rad(pred_angle + w * err)


def draw_text(img, text, org, color=(255, 255, 255), scale=0.7, thickness=2):
    cv2.putText(
        img, text, org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, thickness, cv2.LINE_AA
    )


def stack_same_height(left, right):
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    target_h = max(h1, h2)

    def resize_to_h(img, target_h):
        h, w = img.shape[:2]
        scale = target_h / float(h)
        new_w = int(w * scale)
        return cv2.resize(img, (new_w, target_h))

    left_r = resize_to_h(left, target_h)
    right_r = resize_to_h(right, target_h)
    return np.hstack([left_r, right_r])


def pipeline():
    return (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv flip-method=0 ! "
        "video/x-raw, width=640, height=360, format=BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=BGR ! appsink"
    )


def make_blank_panel(width=700, height=500, title="Waiting..."):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (20, 20, 20)
    draw_text(img, title, (20, 40), (0, 255, 255), 1.0, 2)
    return img


def cam_body_to_world(lateral, forward, yaw):
    """
    +x = right
    -y = camera facing direction
    """
    right_x = math.cos(yaw)
    right_y = math.sin(yaw)

    fwd_x = math.sin(yaw)
    fwd_y = -math.cos(yaw)

    wx = lateral * right_x + forward * fwd_x
    wy = lateral * right_y + forward * fwd_y
    return wx, wy


def yaw_to_draw_angle(yaw):
    return wrap_angle_rad(yaw - math.pi / 2.0)


def make_run_dir(base_dir):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"run_{stamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved: {os.path.abspath(path)}")


def draw_pose_map(title, x, y, yaw, traj, extra_lines=None, color_path=(0, 200, 255)):
    img = np.zeros((MAP_SIZE, MAP_SIZE, 3), dtype=np.uint8)
    img[:] = (20, 20, 20)

    grid = int(MAP_SCALE * 0.10)
    grid = max(grid, 10)

    for gx in range(0, MAP_SIZE, grid):
        cv2.line(img, (gx, 0), (gx, MAP_SIZE), (40, 40, 40), 1)
    for gy in range(0, MAP_SIZE, grid):
        cv2.line(img, (0, gy), (MAP_SIZE, gy), (40, 40, 40), 1)

    cx = MAP_SIZE // 2
    cy = MAP_SIZE // 2
    cv2.line(img, (cx, 0), (cx, MAP_SIZE), (70, 70, 70), 1)
    cv2.line(img, (0, cy), (MAP_SIZE, cy), (70, 70, 70), 1)

    pts = []
    for px, py in traj:
        pts.append((int(cx + px * MAP_SCALE), int(cy - py * MAP_SCALE)))

    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color_path, 2)

    if len(pts) > 0:
        cv2.circle(img, pts[0], 5, (0, 255, 0), -1)
        cv2.circle(img, pts[-1], 6, (0, 0, 255), -1)

        draw_yaw = yaw_to_draw_angle(yaw)
        arrow_len = 25
        ex = int(pts[-1][0] + arrow_len * math.cos(draw_yaw))
        ey = int(pts[-1][1] - arrow_len * math.sin(draw_yaw))
        cv2.arrowedLine(img, pts[-1], (ex, ey), (255, 255, 0), 2, tipLength=0.3)

    draw_text(img, title, (12, 28), (220, 220, 220), 0.8, 2)
    draw_text(img, f"x   = {x:+.3f} m", (12, 65))
    draw_text(img, f"y   = {y:+.3f} m", (12, 95))
    draw_text(img, f"yaw = {math.degrees(yaw):+.2f} deg", (12, 125))
    draw_text(img, f"net = {math.hypot(x, y):.3f} m", (12, 160), (0, 255, 255))

    if extra_lines:
        yy = 195
        for line, col in extra_lines:
            draw_text(img, line, (12, yy), col, 0.65, 2)
            yy += 30

    return img

# =========================================================
# IMU FUNCTIONS
# =========================================================
def safe_mean(values):
    return sum(values) / len(values) if values else 0.0


def safe_std(values):
    if not values:
        return 0.0
    m = safe_mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / len(values))


def accel_to_roll_pitch(ax, ay, az):
    denom = math.sqrt(ay * ay + az * az)
    roll = math.atan2(ay, az)
    pitch = math.atan2(-ax, denom if denom > 1e-9 else 1e-9)
    return roll, pitch


def mag_to_yaw(mx, my, mz, roll, pitch):
    cos_r = math.cos(roll)
    sin_r = math.sin(roll)
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)

    mx_h = mx * cos_p + mz * sin_p
    my_h = mx * sin_r * sin_p + my * cos_r - mz * sin_r * cos_p
    return math.atan2(-my_h, mx_h)


def rotation_matrix_body_to_world(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr]
    ], dtype=float)


def parse_imu_line(line):
    parts = line.strip().split(',')
    if len(parts) != 10:
        return None

    try:
        t_ms = int(parts[0])
        raw_ax = int(parts[1]) * ACCEL_SCALE
        raw_ay = int(parts[2]) * ACCEL_SCALE
        raw_az = int(parts[3]) * ACCEL_SCALE
        raw_mx = int(parts[4]) * MAG_SCALE
        raw_my = int(parts[5]) * MAG_SCALE
        raw_mz = int(parts[6]) * MAG_SCALE
        raw_gx = int(parts[7]) * GYRO_SCALE
        raw_gy = int(parts[8]) * GYRO_SCALE
        raw_gz = int(parts[9]) * GYRO_SCALE
    except ValueError:
        return None

    return {
        "t_ms": t_ms,
        "ax": raw_ax, "ay": raw_ay, "az": raw_az,
        "mx": raw_mx, "my": raw_my, "mz": raw_mz,
        "gx": raw_gx, "gy": raw_gy, "gz": raw_gz,
    }


def calibrate_imu(ser, samples=CALIBRATION_SAMPLES):
    print("\n" + "=" * 60)
    print(f"IMU CALIBRATION: keep robot still ({samples} sample)")
    print("=" * 60)

    accel_x, accel_y, accel_z = [], [], []
    gyro_x, gyro_y, gyro_z = [], [], []
    mag_x, mag_y, mag_z = [], [], []

    collected = 0
    while collected < samples and not stop_event.is_set():
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        sample = parse_imu_line(line)
        if sample is None:
            continue

        accel_x.append(sample["ax"])
        accel_y.append(sample["ay"])
        accel_z.append(sample["az"])
        gyro_x.append(sample["gx"])
        gyro_y.append(sample["gy"])
        gyro_z.append(sample["gz"])
        mag_x.append(sample["mx"])
        mag_y.append(sample["my"])
        mag_z.append(sample["mz"])

        collected += 1
        if collected % 50 == 0:
            print(f"Collected {collected}/{samples}", end="\r")

    bias = {
        "ax": safe_mean(accel_x),
        "ay": safe_mean(accel_y),
        "az": safe_mean(accel_z),
        "gx": safe_mean(gyro_x),
        "gy": safe_mean(gyro_y),
        "gz": safe_mean(gyro_z),
    }

    mag_offset = {"mx": 0.0, "my": 0.0, "mz": 0.0}

    noise = {
        "ax": safe_std(accel_x), "ay": safe_std(accel_y), "az": safe_std(accel_z),
        "gx": safe_std(gyro_x), "gy": safe_std(gyro_y), "gz": safe_std(gyro_z),
        "mx": safe_std(mag_x), "my": safe_std(mag_y), "mz": safe_std(mag_z),
    }

    print("\nCalibration complete.")
    print(f"Bias ax={bias['ax']:+.4f} ay={bias['ay']:+.4f} az={bias['az']:+.4f}")
    print(f"Bias gx={bias['gx']:+.4f} gy={bias['gy']:+.4f} gz={bias['gz']:+.4f}")
    print("=" * 60 + "\n")
    return bias, mag_offset, noise

# =========================================================
# KALMAN 2D
# =========================================================
class Kalman2D:
    def __init__(self):
        self.x = np.zeros((4, 1), dtype=float)
        self.P = np.eye(4, dtype=float) * 0.1

    def predict(self, ax, ay, dt):
        A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1]
        ], dtype=float)

        B = np.array([
            [0.5 * dt * dt, 0],
            [0, 0.5 * dt * dt],
            [dt, 0],
            [0, dt]
        ], dtype=float)

        u = np.array([[ax], [ay]], dtype=float)

        q = KF_ACCEL_NOISE ** 2
        G = np.array([
            [0.5 * dt * dt, 0],
            [0, 0.5 * dt * dt],
            [dt, 0],
            [0, dt]
        ], dtype=float)
        Q = G @ (q * np.eye(2)) @ G.T

        self.x = A @ self.x + B @ u
        self.P = A @ self.P @ A.T + Q

    def update_velocity(self, vx_meas, vy_meas, noise=KF_VEL_MEAS_NOISE):
        H = np.array([
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        z = np.array([[vx_meas], [vy_meas]], dtype=float)
        R = np.eye(2, dtype=float) * (noise ** 2)

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ H) @ self.P

    @property
    def px(self):
        return float(self.x[0, 0])

    @property
    def py(self):
        return float(self.x[1, 0])

    @property
    def vx(self):
        return float(self.x[2, 0])

    @property
    def vy(self):
        return float(self.x[3, 0])

# =========================================================
# IMU DEAD RECKONING
# =========================================================
class IMUDeadReckoning:
    def __init__(self, bias, mag_offset):
        self.bias = bias
        self.mag_offset = mag_offset

        self.filtered_ax = 0.0
        self.filtered_ay = 0.0
        self.filtered_az = GRAVITY
        self.filtered_gx = 0.0
        self.filtered_gy = 0.0
        self.filtered_gz = 0.0
        self.filtered_mx = 0.0
        self.filtered_my = 0.0
        self.filtered_mz = 0.0

        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.orientation_initialized = False

        self.prev_t_ms = None
        self.stationary_counter = 0
        self.is_stationary = False

        self.kf = Kalman2D()
        self.traj = deque(maxlen=4000)
        self.traj.append((0.0, 0.0))

        self.origin_x = None
        self.origin_y = None
        self.origin_yaw = None

        self.history = {
            "t": [],
            "x": [],
            "y": [],
            "vx": [],
            "vy": [],
            "speed": [],
            "drift": [],
            "yaw_deg": [],
            "roll_deg": [],
            "pitch_deg": [],
            "stationary": [],
            "ax_world": [],
            "ay_world": [],
        }

    def process(self, sample):
        t_ms = sample["t_ms"]

        if self.prev_t_ms is None:
            self.prev_t_ms = t_ms
            return None

        dt = (t_ms - self.prev_t_ms) / 1000.0
        self.prev_t_ms = t_ms

        if dt <= 0.0 or dt > MAX_DT:
            return None

        ax = sample["ax"] - self.bias["ax"]
        ay = sample["ay"] - self.bias["ay"]
        az = sample["az"] - self.bias["az"]
        gx = sample["gx"] - self.bias["gx"]
        gy = sample["gy"] - self.bias["gy"]
        gz = sample["gz"] - self.bias["gz"]
        mx = sample["mx"] - self.mag_offset["mx"]
        my = sample["my"] - self.mag_offset["my"]
        mz = sample["mz"] - self.mag_offset["mz"]

        self.filtered_ax = ema(ALPHA_ACCEL, ax, self.filtered_ax)
        self.filtered_ay = ema(ALPHA_ACCEL, ay, self.filtered_ay)
        self.filtered_az = ema(ALPHA_ACCEL, az, self.filtered_az)
        self.filtered_gx = ema(ALPHA_GYRO, gx, self.filtered_gx)
        self.filtered_gy = ema(ALPHA_GYRO, gy, self.filtered_gy)
        self.filtered_gz = ema(ALPHA_GYRO, gz, self.filtered_gz)
        self.filtered_mx = ema(ALPHA_MAG, mx, self.filtered_mx)
        self.filtered_my = ema(ALPHA_MAG, my, self.filtered_my)
        self.filtered_mz = ema(ALPHA_MAG, mz, self.filtered_mz)

        gx_db = 0.0 if abs(self.filtered_gx) < GYRO_DEADBAND else self.filtered_gx
        gy_db = 0.0 if abs(self.filtered_gy) < GYRO_DEADBAND else self.filtered_gy
        gz_db = 0.0 if abs(self.filtered_gz) < GYRO_DEADBAND else self.filtered_gz

        accel_roll, accel_pitch = accel_to_roll_pitch(
            self.filtered_ax, self.filtered_ay, self.filtered_az
        )
        mag_yaw = mag_to_yaw(
            self.filtered_mx, self.filtered_my, self.filtered_mz,
            self.roll, self.pitch
        )

        gx_rad = math.radians(gx_db)
        gy_rad = math.radians(gy_db)
        gz_rad = math.radians(gz_db)

        if not self.orientation_initialized:
            self.roll = accel_roll
            self.pitch = accel_pitch
            self.yaw = mag_yaw
            self.orientation_initialized = True
            return None

        self.roll = CF_ALPHA_RP * (self.roll + gx_rad * dt) + (1.0 - CF_ALPHA_RP) * accel_roll
        self.pitch = CF_ALPHA_RP * (self.pitch + gy_rad * dt) + (1.0 - CF_ALPHA_RP) * accel_pitch

        gyro_yaw = self.yaw + gz_rad * dt
        yaw_error = wrap_angle_rad(mag_yaw - gyro_yaw)
        self.yaw = wrap_angle_rad(gyro_yaw + YAW_MAG_CORRECTION * yaw_error)

        R_bw = rotation_matrix_body_to_world(self.roll, self.pitch, self.yaw)
        a_body = np.array([[self.filtered_ax], [self.filtered_ay], [self.filtered_az]], dtype=float)
        a_world = R_bw @ a_body

        ax_world = float(a_world[0, 0])
        ay_world = float(a_world[1, 0])
        az_world = float(a_world[2, 0] - GRAVITY)

        ax_world = 0.0 if abs(ax_world) < ACCEL_DEADBAND else ax_world
        ay_world = 0.0 if abs(ay_world) < ACCEL_DEADBAND else ay_world

        linacc_norm = math.sqrt(ax_world**2 + ay_world**2 + az_world**2)
        gyro_norm = math.sqrt(gx_db**2 + gy_db**2 + gz_db**2)

        candidate_stationary = (
            linacc_norm < STATIONARY_LINACC_TOL and
            gyro_norm < STATIONARY_GYRO_TOL
        )

        if candidate_stationary:
            self.stationary_counter += 1
        else:
            self.stationary_counter = max(0, self.stationary_counter - STATIONARY_COUNT_OFF)

        if self.stationary_counter >= STATIONARY_COUNT_ON:
            self.is_stationary = True
        elif self.stationary_counter == 0:
            self.is_stationary = False

        self.kf.predict(ax_world, ay_world, dt)

        if self.is_stationary:
            self.kf.update_velocity(0.0, 0.0, noise=KF_VEL_MEAS_NOISE)

        x = self.kf.px
        y = self.kf.py
        vx = self.kf.vx
        vy = self.kf.vy

        if self.origin_x is None:
            self.origin_x = x
            self.origin_y = y
            self.origin_yaw = self.yaw

        dxw = x - self.origin_x
        dyw = y - self.origin_y

        right0_x = math.cos(self.origin_yaw)
        right0_y = math.sin(self.origin_yaw)

        fwd0_x = math.sin(self.origin_yaw)
        fwd0_y = -math.cos(self.origin_yaw)

        x_local = dxw * right0_x + dyw * right0_y
        fwd_local = dxw * fwd0_x + dyw * fwd0_y
        y_local = -fwd_local

        yaw_local = wrap_angle_rad(self.yaw - self.origin_yaw)

        speed = math.sqrt(vx ** 2 + vy ** 2)
        drift = math.sqrt(x_local ** 2 + y_local ** 2)

        self.traj.append((x_local, y_local))

        t_sec = t_ms / 1000.0
        self.history["t"].append(t_sec)
        self.history["x"].append(x_local)
        self.history["y"].append(y_local)
        self.history["vx"].append(vx)
        self.history["vy"].append(vy)
        self.history["speed"].append(speed)
        self.history["drift"].append(drift)
        self.history["yaw_deg"].append(math.degrees(yaw_local))
        self.history["roll_deg"].append(math.degrees(self.roll))
        self.history["pitch_deg"].append(math.degrees(self.pitch))
        self.history["stationary"].append(1 if self.is_stationary else 0)
        self.history["ax_world"].append(ax_world)
        self.history["ay_world"].append(ay_world)

        return {
            "timestamp_ms": t_ms,
            "dt_s": dt,
            "roll": self.roll,
            "pitch": self.pitch,
            "yaw": yaw_local,
            "yaw_deg": math.degrees(yaw_local),
            "x": x_local,
            "y": y_local,
            "vx": vx,
            "vy": vy,
            "speed": speed,
            "drift": drift,
            "ax_world": ax_world,
            "ay_world": ay_world,
            "stationary": self.is_stationary,
        }

    def make_frame(self, result):
        if result is None:
            return make_blank_panel(title="IMU waiting...")

        extra = [
            (f"vx = {result['vx']:+.3f} m/s", (255, 255, 0)),
            (f"vy = {result['vy']:+.3f} m/s", (255, 255, 0)),
            (f"speed = {result['speed']:.3f} m/s", (0, 255, 255)),
            (f"stationary = {'YES' if result['stationary'] else 'NO'}", (0, 255, 0) if result['stationary'] else (0, 0, 255)),
            (f"yaw = {result['yaw_deg']:+.2f} deg", (220, 220, 220)),
        ]
        return draw_pose_map(
            "IMU Trajectory",
            result["x"], result["y"], result["yaw"],
            self.traj, extra_lines=extra,
            color_path=(255, 180, 0)
        )

# =========================================================
# VO
# =========================================================
class VO:
    def __init__(self):
        self.cap = cv2.VideoCapture(pipeline(), cv2.CAP_GSTREAMER)
        self.enabled = self.cap.isOpened()

        if not self.enabled:
            print("[ERROR] Camera could not be opened")
            return

        print("[INFO] Camera opened")

        self.prev = None
        self.prev_pts = None
        self.prev_t = None

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.path = 0.0
        self.traj = deque(maxlen=4000)

        self.s_forward = 0.0
        self.s_lateral = 0.0
        self.s_dyaw = 0.0

        self.feature_max_corners = 250
        self.feature_quality = 0.01
        self.feature_min_distance = 7
        self.feature_block_size = 7

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        self.seq = 0

        self.history = {
            "t": [],
            "x": [],
            "y": [],
            "yaw_deg": [],
            "tracks": [],
            "inliers": [],
            "ratio": [],
            "dt": [],
            "accepted": [],
            "path": [],
            "drift": [],
        }

    def get_features(self, gray):
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.feature_max_corners,
            qualityLevel=self.feature_quality,
            minDistance=self.feature_min_distance,
            blockSize=self.feature_block_size
        )

    def make_map(self):
        extra = [
            (f"path = {self.path:.3f} m", (0, 255, 255)),
            (f"net = {math.hypot(self.x, self.y):.3f} m", (0, 255, 255)),
        ]
        return draw_pose_map(
            "VO Trajectory",
            self.x, self.y, self.yaw,
            self.traj, extra_lines=extra,
            color_path=(0, 200, 255)
        )

    def update(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None, None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        now = time.time()

        if self.prev is None:
            self.prev = gray
            self.prev_pts = self.get_features(gray)
            self.prev_t = now
            self.traj.append((0.0, 0.0))

            dbg = frame.copy()
            draw_text(dbg, "INIT: first frame", (10, 30), (0, 255, 255))
            map_img = self.make_map()
            return stack_same_height(dbg, map_img), {
                "timestamp": now,
                "seq": self.seq,
                "accepted": False,
                "x": self.x,
                "y": self.y,
                "yaw": self.yaw,
                "forward": 0.0,
                "lateral": 0.0,
                "dyaw": 0.0,
                "dt": 0.0,
                "tracks": 0,
                "inliers": 0,
                "ratio": 0.0,
            }

        if self.prev_pts is None or len(self.prev_pts) < VO_MIN_TRACKS:
            self.prev_pts = self.get_features(self.prev)

        if self.prev_pts is None:
            self.prev = gray
            self.prev_t = now
            dbg = frame.copy()
            draw_text(dbg, "No features", (10, 30), (0, 0, 255))
            map_img = self.make_map()
            return stack_same_height(dbg, map_img), None

        next_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev, gray, self.prev_pts, None, **self.lk_params
        )

        dbg = frame.copy()

        if next_pts is None or st is None:
            self.prev = gray
            self.prev_pts = self.get_features(gray)
            self.prev_t = now
            draw_text(dbg, "Optical flow failed", (10, 30), (0, 0, 255))
            map_img = self.make_map()
            return stack_same_height(dbg, map_img), None

        good_prev = self.prev_pts[st.flatten() == 1]
        good_next = next_pts[st.flatten() == 1]

        if len(good_prev) < VO_MIN_TRACKS:
            self.prev = gray
            self.prev_pts = self.get_features(gray)
            self.prev_t = now
            draw_text(dbg, f"Too few tracks: {len(good_prev)}", (10, 30), (0, 0, 255))
            map_img = self.make_map()
            return stack_same_height(dbg, map_img), None

        M, inliers = cv2.estimateAffinePartial2D(
            good_prev, good_next, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )

        if M is None:
            self.prev = gray
            self.prev_pts = self.get_features(gray)
            self.prev_t = now
            draw_text(dbg, "Affine failed", (10, 30), (0, 0, 255))
            map_img = self.make_map()
            return stack_same_height(dbg, map_img), None

        a, _, tx = M[0]
        c, _, ty = M[1]

        dyaw = -math.atan2(c, a)

        img_dx = -tx / PIXELS_PER_METER_X
        img_dy = -ty / PIXELS_PER_METER_Y

        forward = img_dy
        lateral = img_dx

        lateral *= LATERAL_SUPPRESS

        self.s_forward = ema(VO_EMA_ALPHA, forward, self.s_forward)
        self.s_lateral = ema(VO_EMA_ALPHA, lateral, self.s_lateral)
        self.s_dyaw = ema(VO_YAW_ALPHA, dyaw, self.s_dyaw)

        forward = self.s_forward
        lateral = self.s_lateral
        dyaw = self.s_dyaw

        dt = now - self.prev_t if self.prev_t is not None else 0.0

        inlier_count = int(np.sum(inliers)) if inliers is not None else len(good_prev)
        inlier_ratio = inlier_count / len(good_prev) if len(good_prev) > 0 else 0.0

        accepted = (
            inlier_count >= VO_MIN_INLIERS and
            inlier_ratio >= VO_MIN_RATIO and
            dt > 1e-3
        )

        mask = (
            inliers.flatten().astype(bool)
            if inliers is not None else
            np.ones(len(good_prev), dtype=bool)
        )

        for p0, p1, keep in zip(good_prev, good_next, mask):
            x0, y0 = p0.ravel()
            x1, y1 = p1.ravel()
            col = (0, 255, 0) if keep else (0, 0, 255)
            cv2.circle(dbg, (int(x1), int(y1)), 2, col, -1)
            cv2.line(dbg, (int(x0), int(y0)), (int(x1), int(y1)), col, 1)

        if accepted:
            wx, wy = cam_body_to_world(lateral, forward, self.yaw)

            self.x += wx
            self.y += wy
            self.yaw = wrap_angle_rad(self.yaw + dyaw)
            self.path += math.hypot(wx, wy)
            self.traj.append((self.x, self.y))
            self.seq += 1

        status_text = "ACCEPT" if accepted else "REJECT"
        status_color = (0, 255, 0) if accepted else (0, 0, 255)

        draw_text(dbg, f"tracks:{len(good_prev)} inliers:{inlier_count} ratio:{inlier_ratio:.2f}",
                  (10, 25), (0, 255, 0), 0.60, 2)
        draw_text(dbg, status_text, (10, 60), status_color, 1.1, 3)

        draw_text(dbg, f"forward:{forward:+.4f} m", (10, 105), (255, 255, 0), 0.75, 2)
        draw_text(dbg, f"lateral:{lateral:+.4f} m", (10, 140), (255, 255, 0), 0.75, 2)
        draw_text(dbg, f"dyaw:{math.degrees(dyaw):+.3f} deg  dt:{dt:.3f}s",
                  (10, 175), (255, 255, 0), 0.70, 2)
        draw_text(dbg, f"x:{self.x:+.3f}  y:{self.y:+.3f}", (10, 215), (0, 255, 255), 0.80, 2)
        draw_text(dbg, f"net disp:{math.hypot(self.x, self.y):.3f} m", (10, 250), (0, 255, 255), 0.80, 2)
        draw_text(dbg, f"path len:{self.path:.3f} m", (10, 285), (0, 255, 255), 0.80, 2)

        map_img = self.make_map()
        out = stack_same_height(dbg, map_img)

        result = {
            "timestamp": now,
            "seq": self.seq,
            "accepted": accepted,
            "x": self.x,
            "y": self.y,
            "yaw": self.yaw,
            "forward": forward,
            "lateral": lateral,
            "dyaw": dyaw,
            "dt": dt,
            "tracks": len(good_prev),
            "inliers": inlier_count,
            "ratio": inlier_ratio,
            "path": self.path,
        }

        self.history["t"].append(now)
        self.history["x"].append(self.x)
        self.history["y"].append(self.y)
        self.history["yaw_deg"].append(math.degrees(self.yaw))
        self.history["tracks"].append(len(good_prev))
        self.history["inliers"].append(inlier_count)
        self.history["ratio"].append(inlier_ratio)
        self.history["dt"].append(dt)
        self.history["accepted"].append(1 if accepted else 0)
        self.history["path"].append(self.path)
        self.history["drift"].append(math.hypot(self.x, self.y))

        self.prev = gray
        self.prev_pts = self.get_features(gray)
        self.prev_t = now

        return out, result

    def release(self):
        if self.cap is not None:
            self.cap.release()

# =========================================================
# FUSION
# =========================================================
class SimpleFusion:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.path = 0.0
        self.traj = deque(maxlen=4000)
        self.traj.append((0.0, 0.0))

        self.last_vo_seq = -1
        self.last_imu_x = None
        self.last_imu_y = None

        self.history = {
            "t": [],
            "x": [],
            "y": [],
            "yaw_deg": [],
            "path": [],
            "drift": [],
        }

    def update(self, imu_res, vo_res):
        if vo_res is None or not vo_res.get("accepted", False):
            return None

        if vo_res["seq"] == self.last_vo_seq:
            return None

        self.last_vo_seq = vo_res["seq"]

        dt = vo_res.get("dt", 0.0)
        forward = vo_res.get("forward", 0.0)
        lateral = vo_res.get("lateral", 0.0)
        dyaw_vo = vo_res.get("dyaw", 0.0)

        yaw_pred = wrap_angle_rad(self.yaw + dyaw_vo)

        if imu_res is not None:
            yaw_fused = blend_angle(yaw_pred, imu_res["yaw"], FUSION_IMU_YAW_WEIGHT)
        else:
            yaw_fused = yaw_pred

        vo_dx_w, vo_dy_w = cam_body_to_world(lateral, forward, yaw_fused)

        imu_dx_w = 0.0
        imu_dy_w = 0.0
        if imu_res is not None:
            if self.last_imu_x is None:
                self.last_imu_x = imu_res["x"]
                self.last_imu_y = imu_res["y"]
            else:
                imu_dx_w = imu_res["x"] - self.last_imu_x
                imu_dy_w = imu_res["y"] - self.last_imu_y
                self.last_imu_x = imu_res["x"]
                self.last_imu_y = imu_res["y"]

        dx_w = (1.0 - FUSION_IMU_POS_WEIGHT) * vo_dx_w + FUSION_IMU_POS_WEIGHT * imu_dx_w
        dy_w = (1.0 - FUSION_IMU_POS_WEIGHT) * vo_dy_w + FUSION_IMU_POS_WEIGHT * imu_dy_w

        self.x += dx_w
        self.y += dy_w
        self.yaw = yaw_fused
        self.path += math.hypot(dx_w, dy_w)
        self.traj.append((self.x, self.y))

        now = time.time()
        self.history["t"].append(now)
        self.history["x"].append(self.x)
        self.history["y"].append(self.y)
        self.history["yaw_deg"].append(math.degrees(self.yaw))
        self.history["path"].append(self.path)
        self.history["drift"].append(math.hypot(self.x, self.y))

        return {
            "timestamp": now,
            "dt": dt,
            "x": self.x,
            "y": self.y,
            "yaw": self.yaw,
            "path": self.path,
            "vo_dx_w": vo_dx_w,
            "vo_dy_w": vo_dy_w,
            "imu_dx_w": imu_dx_w,
            "imu_dy_w": imu_dy_w,
        }

    def make_frame(self, result, imu_res, vo_res):
        if result is None:
            return make_blank_panel(title="Fusion waiting...")

        extra = []
        if imu_res is not None:
            extra.append((f"imu yaw = {imu_res['yaw_deg']:+.2f} deg", (255, 220, 120)))
        if vo_res is not None:
            extra.append((f"vo dyaw = {math.degrees(vo_res['dyaw']):+.3f} deg", (120, 220, 255)))
            extra.append((f"vo fwd/lateral = {vo_res['forward']:+.3f} / {vo_res['lateral']:+.3f}", (120, 220, 255)))

        extra.append((f"path = {result['path']:.3f} m", (0, 255, 255)))
        extra.append((f"dt = {result['dt']:.3f} s", (220, 220, 220)))

        return draw_pose_map(
            "IMU + VO Fusion",
            result["x"], result["y"], result["yaw"],
            self.traj, extra_lines=extra,
            color_path=(255, 0, 200)
        )

# =========================================================
# PLOTTING
# =========================================================
def _normalize_time(t):
    if not t:
        return []
    t0 = t[0]
    return [v - t0 for v in t]


def plot_xy(x, y, title, path, label=None):
    if len(x) < 1 or len(y) < 1:
        return
    fig = plt.figure(figsize=(6, 5))
    plt.plot(x, y, linewidth=2, label=label if label else None)
    plt.scatter([x[0]], [y[0]], marker="o", s=60, label="Start")
    plt.scatter([x[-1]], [y[-1]], marker="x", s=80, label="End")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True)
    if label:
        plt.legend()
    else:
        handles, labels = plt.gca().get_legend_handles_labels()
        if labels:
            plt.legend()
    save_plot(fig, path)


def plot_imu_orientation(history, path):
    if not history["t"]:
        return
    t = _normalize_time(history["t"])
    fig = plt.figure(figsize=(8, 4.5))
    plt.plot(t, history["roll_deg"], label="roll")
    plt.plot(t, history["pitch_deg"], label="pitch")
    plt.plot(t, history["yaw_deg"], label="yaw")
    plt.xlabel("time (s)")
    plt.ylabel("angle (deg)")
    plt.title("IMU Orientation vs Time")
    plt.grid(True)
    plt.legend()
    save_plot(fig, path)


def plot_imu_velocity(history, path):
    if not history["t"]:
        return
    t = _normalize_time(history["t"])
    fig = plt.figure(figsize=(8, 4.5))
    plt.plot(t, history["vx"], label="vx")
    plt.plot(t, history["vy"], label="vy")
    plt.plot(t, history["speed"], label="speed")
    plt.plot(t, history["stationary"], label="stationary flag")
    plt.xlabel("time (s)")
    plt.ylabel("velocity (m/s)")
    plt.title("IMU Velocity vs Time")
    plt.grid(True)
    plt.legend()
    save_plot(fig, path)


def plot_drift(t, drift, title, path, ylabel="drift (m)"):
    if not t:
        return
    tt = _normalize_time(t)
    fig = plt.figure(figsize=(8, 4.5))
    plt.plot(tt, drift, linewidth=2)
    plt.xlabel("time (s)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    save_plot(fig, path)


def plot_calibration_noise(noise_dict, path):
    if not noise_dict:
        return
    keys = ["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"]
    values = [noise_dict.get(k, 0.0) for k in keys]
    fig = plt.figure(figsize=(8, 4.5))
    plt.bar(keys, values)
    plt.xlabel("signal")
    plt.ylabel("standard deviation")
    plt.title("Calibration Noise Summary")
    plt.grid(True, axis="y")
    save_plot(fig, path)


def plot_vo_tracking_quality(history, path):
    if not history["t"]:
        return
    t = _normalize_time(history["t"])
    fig = plt.figure(figsize=(8, 4.5))
    plt.plot(t, history["tracks"], label="tracks")
    plt.plot(t, history["inliers"], label="inliers")
    plt.plot(t, history["ratio"], label="inlier ratio")
    plt.xlabel("time (s)")
    plt.ylabel("count / ratio")
    plt.title("VO Tracking Quality")
    plt.grid(True)
    plt.legend()
    save_plot(fig, path)


def plot_imu_vs_vo_trajectory(imu_hist, vo_hist, path):
    if not imu_hist["x"] or not vo_hist["x"]:
        return
    fig = plt.figure(figsize=(6, 5))
    plt.plot(imu_hist["x"], imu_hist["y"], linewidth=2, label="IMU dead reckoning")
    plt.plot(vo_hist["x"], vo_hist["y"], linewidth=2, label="VIO / VO estimate")
    plt.scatter([imu_hist["x"][0]], [imu_hist["y"][0]], marker="o", s=60)
    plt.scatter([imu_hist["x"][-1]], [imu_hist["y"][-1]], marker="x", s=80)
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("IMU vs VIO Trajectory Comparison")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    save_plot(fig, path)


def plot_drift_comparison(imu_hist, vo_hist, path):
    if not imu_hist["t"] or not vo_hist["t"]:
        return
    fig = plt.figure(figsize=(8, 4.5))
    plt.plot(_normalize_time(imu_hist["t"]), imu_hist["drift"], label="IMU drift")
    plt.plot(_normalize_time(vo_hist["t"]), vo_hist["drift"], label="VO/VIO drift")
    plt.xlabel("time (s)")
    plt.ylabel("distance from start (m)")
    plt.title("Drift Comparison: IMU vs VIO")
    plt.grid(True)
    plt.legend()
    save_plot(fig, path)


def plot_path_length_comparison(imu_hist, vo_hist, fused_hist, path):
    imu_len = 0.0
    vo_len = 0.0
    fused_len = 0.0

    if len(imu_hist["x"]) > 1:
        for i in range(1, len(imu_hist["x"])):
            imu_len += math.hypot(
                imu_hist["x"][i] - imu_hist["x"][i - 1],
                imu_hist["y"][i] - imu_hist["y"][i - 1]
            )

    if vo_hist["path"]:
        vo_len = vo_hist["path"][-1]

    if fused_hist["path"]:
        fused_len = fused_hist["path"][-1]

    labels = ["IMU", "VO/VIO", "IMU+VO Fusion"]
    values = [imu_len, vo_len, fused_len]

    fig = plt.figure(figsize=(7, 4.5))
    plt.bar(labels, values)
    plt.ylabel("path length (m)")
    plt.title("Path Length Comparison")
    plt.grid(True, axis="y")
    save_plot(fig, path)


def save_all_analysis(run_dir, imu_dr, vo_obj, fusion_obj, noise_dict):
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("ANALYSIS PLOTS SAVING")
    print("=" * 70)

    # IMU
    plot_xy(
        imu_dr.history["x"],
        imu_dr.history["y"],
        "IMU Dead Reckoning Trajectory",
        os.path.join(plots_dir, "01_imu_dead_reckoning_trajectory.png"),
    )

    plot_imu_orientation(
        imu_dr.history,
        os.path.join(plots_dir, "02_imu_orientation_vs_time.png"),
    )

    plot_imu_velocity(
        imu_dr.history,
        os.path.join(plots_dir, "03_imu_velocity_vs_time.png"),
    )

    plot_drift(
        imu_dr.history["t"],
        imu_dr.history["drift"],
        "IMU Drift vs Time",
        os.path.join(plots_dir, "04_imu_drift_vs_time.png"),
    )

    plot_calibration_noise(
        noise_dict,
        os.path.join(plots_dir, "05_calibration_noise_summary.png"),
    )

    # VO / VIO
    plot_xy(
        vo_obj.history["x"],
        vo_obj.history["y"],
        "VIO / VO Trajectory",
        os.path.join(plots_dir, "06_vio_trajectory.png"),
    )

    plot_imu_vs_vo_trajectory(
        imu_dr.history,
        vo_obj.history,
        os.path.join(plots_dir, "07_imu_vs_vio_trajectory_comparison.png"),
    )

    plot_drift_comparison(
        imu_dr.history,
        vo_obj.history,
        os.path.join(plots_dir, "08_drift_comparison_imu_vs_vio.png"),
    )

    plot_vo_tracking_quality(
        vo_obj.history,
        os.path.join(plots_dir, "09_tracking_quality.png"),
    )

    plot_path_length_comparison(
        imu_dr.history,
        vo_obj.history,
        fusion_obj.history,
        os.path.join(plots_dir, "10_path_length_comparison.png"),
    )

    print(f"[DONE] All plots saved to: {os.path.abspath(plots_dir)}")
    print("=" * 70 + "\n")

# =========================================================
# THREADS
# =========================================================
runtime = {
    "imu_dr": None,
    "vo_obj": None,
    "fusion_obj": None,
    "imu_ser": None,
}


def imu_worker(port, baud, calib_samples):
    ser = None
    try:
        ser = serial.Serial(port, baud, timeout=1)
        runtime["imu_ser"] = ser
        time.sleep(2)

        bias, mag_offset, noise = calibrate_imu(ser, calib_samples)
        dr = IMUDeadReckoning(bias, mag_offset)

        with state_lock:
            shared["imu_ok"] = True
            shared["imu_frame"] = make_blank_panel(title="IMU running, waiting for data...")
            shared["imu_noise"] = noise

        runtime["imu_dr"] = dr

        while not stop_event.is_set():
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            sample = parse_imu_line(line)
            if sample is None:
                continue

            result = dr.process(sample)
            if result is None:
                continue

            frame = dr.make_frame(result)

            with state_lock:
                shared["imu_result"] = result
                shared["imu_frame"] = frame

    except serial.SerialException as e:
        print(f"[IMU] Serial error: {e}")
        with state_lock:
            shared["imu_ok"] = False
            shared["imu_frame"] = make_blank_panel(title=f"IMU serial error: {e}")

    except Exception as e:
        print(f"[IMU] Error: {e}")
        with state_lock:
            shared["imu_ok"] = False
            shared["imu_frame"] = make_blank_panel(title=f"IMU error: {e}")

    finally:
        if ser is not None and ser.is_open:
            ser.close()


def vo_worker():
    vo = VO()
    runtime["vo_obj"] = vo

    if not vo.enabled:
        with state_lock:
            shared["vo_ok"] = False
            shared["vo_frame"] = make_blank_panel(title="VO camera could not be opened")
        return

    with state_lock:
        shared["vo_ok"] = True

    try:
        while not stop_event.is_set():
            frame, result = vo.update()
            if frame is None:
                continue

            with state_lock:
                shared["vo_frame"] = frame
                if result is not None:
                    shared["vo_result"] = result

    except Exception as e:
        print(f"[VO] Error: {e}")
        with state_lock:
            shared["vo_ok"] = False
            shared["vo_frame"] = make_blank_panel(title=f"VO error: {e}")
    finally:
        vo.release()


def fusion_worker():
    fusion = SimpleFusion()
    runtime["fusion_obj"] = fusion

    with state_lock:
        shared["fusion_ok"] = True
        shared["fused_frame"] = make_blank_panel(title="Fusion waiting...")

    try:
        while not stop_event.is_set():
            with state_lock:
                imu_res = shared["imu_result"]
                vo_res = shared["vo_result"]

            fused = fusion.update(imu_res, vo_res)
            if fused is not None:
                frame = fusion.make_frame(fused, imu_res, vo_res)
                with state_lock:
                    shared["fused_result"] = fused
                    shared["fused_frame"] = frame
            else:
                with state_lock:
                    current = shared["fused_result"]
                if current is not None:
                    frame = fusion.make_frame(current, imu_res, vo_res)
                    with state_lock:
                        shared["fused_frame"] = frame

            time.sleep(0.01)

    except Exception as e:
        print(f"[FUSION] Error: {e}")
        with state_lock:
            shared["fusion_ok"] = False
            shared["fused_frame"] = make_blank_panel(title=f"Fusion error: {e}")

# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="IMU + VO + Fusion web viewer")
    parser.add_argument("--host", default=WEB_HOST, help="Flask host")
    parser.add_argument("--port", default=WEB_PORT, type=int, help="Flask port")
    parser.add_argument("--serial-port", default=SERIAL_PORT, help="IMU serial port")
    parser.add_argument("--baud", default=BAUD_RATE, type=int, help="IMU baud")
    parser.add_argument("--calib", default=CALIBRATION_SAMPLES, type=int, help="IMU calibration samples")
    parser.add_argument("--show-ip", default="JETSON_IP", help="IP/hostname to print")
    parser.add_argument("--results-dir", default=RESULTS_DIR, help="Plot output directory")
    args = parser.parse_args()

    run_dir = make_run_dir(args.results_dir)

    with state_lock:
        shared["imu_frame"] = make_blank_panel(title="IMU starting...")
        shared["vo_frame"] = make_blank_panel(title="VO starting...")
        shared["fused_frame"] = make_blank_panel(title="Fusion starting...")

    imu_thread = threading.Thread(
        target=imu_worker,
        args=(args.serial_port, args.baud, args.calib),
        daemon=True
    )
    vo_thread = threading.Thread(
        target=vo_worker,
        daemon=True
    )
    fusion_thread = threading.Thread(
        target=fusion_worker,
        daemon=True
    )

    imu_thread.start()
    vo_thread.start()
    fusion_thread.start()

    print("=" * 70)
    print("WEB INTERFACE")
    print(f"http://{args.show_ip}:{args.port}")
    print(f"Results dir: {os.path.abspath(run_dir)}")
    print("=" * 70)

    try:
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            use_reloader=False
        )
    except KeyboardInterrupt:
        print("\n[INFO] Stopping by user...")
    finally:
        stop_event.set()
        time.sleep(1.0)

        imu_dr = runtime.get("imu_dr")
        vo_obj = runtime.get("vo_obj")
        fusion_obj = runtime.get("fusion_obj")
        noise_dict = shared.get("imu_noise")

        try:
            if imu_dr is not None and vo_obj is not None and fusion_obj is not None:
                save_all_analysis(run_dir, imu_dr, vo_obj, fusion_obj, noise_dict)
            else:
                print("[WARN] Analysis plots could not be saved completely; runtime objects missing.")
        except Exception as e:
            print(f"[ERROR] Failed to save plots: {e}")

        ser = runtime.get("imu_ser")
        if ser is not None and ser.is_open:
            ser.close()

        if vo_obj is not None:
            vo_obj.release()


if __name__ == "__main__":
    main()