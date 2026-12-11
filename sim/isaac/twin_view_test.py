#!/usr/bin/env python3
"""트윈 실시간 화면 시험 (서버에서 실행).

Isaac Sim 이 돌리는 장면을 웹페이지에 실시간으로 보여 줄 수 있는지 판단하기 위한 시험용 시뮬레이터다.
화면 없이 Isaac Sim 을 켜고, 방 두 개가 문으로 이어진 장면에서 로봇 모형을 움직이며, 같은 프로그램 안의
작은 웹 서버로 (1) 렌더링한 그림과 (2) 로봇 상태를 내보낸다. 페이지는 static/twin_test.html 이다.

  실행:  bash run_twin_view.sh                 (환경 설정 포함. 끝낼 때는 Ctrl+C)
  보기:  내 PC 에서  ssh -N -L 8090:localhost:8090 user@server  실행 후  http://localhost:8090

장면은 두 가지다.
  - 기본: 웹 콘솔의 간이 2D 시뮬레이션과 같은 배치 (바깥 벽 8 m x 3 m, 가운데 벽에 0.9 m 문, 책상 둘, 의자 하나).
  - --site 이름: 로봇이 만든 지도에서 뽑은 실제 환경 (twin/sites/이름/. twin/build_site.sh 가 만든 USD 를 불러온다).
    좌표가 지도와 같고, 순찰은 실제 주행 경로(1015호 문 안 → 복도 → 1014호 문 안)를 따라 오간다.
      bash run_twin_view.sh --site corridor_1               벽을 0.6 m 로 자른 환경 (위에서 안이 보인다)
      bash run_twin_view.sh --site corridor_1 --full-walls  벽 높이 그대로 (2.6 m)
로봇은 TurtleBot3 Burger 크기의 임시 모형(상자)이다. PhysX 가 속도 명령대로 움직이고 벽과의 충돌을 처리한다.
바퀴와 관절이 있는 진짜 TurtleBot3 모델은 다음 단계에서 이 자리에 넣는다.

주소
  GET  /                    페이지
  GET  /frame.jpg?after=N   N 번보다 새 그림이 나올 때까지 기다렸다가 준다. 헤더에 번호와 찍은 시각이 들어 있다
  GET  /stream.mjpg         같은 그림을 끊임없이 이어 보내는 방식 (<img> 하나로 볼 때)
  GET  /api/stream          로봇 상태 스트림 (SSE)
  GET  /api/state, /api/world, /api/time
  POST /api/mode {mode: patrol|manual}   /api/cmd {v, w}   /api/view {view: overview|top|follow|route}   /api/reset

실험용 (--exp. exp/ 폴더의 실험 프로그램이 쓴다)
  로봇은 처음부터 직접 조종 방식이고, 가상 라이다(360개, 10 Hz, 12 m)와 장애물 네 개(상자, 사람 크기 원통, 복도를 막는 가로대, 넓은 수레)가 생긴다.
  장애물은 쓰지 않을 때 멀리 치워 두었다가 배치 요청이 오면 그 자리에 놓는다. 속도를 주면 그 속도로 움직인다.
  GET  /api/exp/obs         라이다 한 바퀴, 로봇 자세, 닿은 것, 장애물의 실제 위치(채점용)
  POST /api/exp/setup {robot: [x, y, yaw], obstacles: [{id, pos: [x, y], yaw_deg, vel: [vx, vy], trigger: {axis, gt|lt}, travel_m}]}
                        keep_robot: true 를 주면 로봇은 그대로 두고 장애물만 바꾼다 (주행 중에 물체를 치우거나 옮길 때)
  POST /api/exp/mirror {pose: [x, y, yaw], things: [{id, xy: [x, y], size: [길 방향, 폭 방향], yaw_deg}]}
                        비추기: 실제 로봇이 다니는 동안 이 장면을 그 로봇의 트윈으로 쓴다 (web/mission_web.py 가 부른다).
                        로봇 모형을 속도 명령 대신 받은 자리(실제 로봇이 추정한 위치)로 옮기고, 트윈에 넣은 물체를 주황 상자로 세운다.
                        pose 나 things 를 빼면 그 부분은 그대로 둔다. {off: true} 나 새 배치(/api/exp/setup)가 오면 비추기를 끝낸다.
  POST /api/exp/record {name: 이름, view: 보기}  화면을 --record-dir 아래 이름.mp4 로 녹화하기 시작한다.  {stop: true} 로 끝낸다.
                        한 장이 시뮬레이션 한 걸음이라 영상의 시간은 시뮬레이션 시간과 같다. 이름.frames.json 에 장마다의 시뮬레이션 시각이 남는다
"""
import argparse
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "static", "twin_test.html")

ap = argparse.ArgumentParser(description="트윈 실시간 화면 시험")
ap.add_argument("--gpu", type=int, default=int(os.environ.get("LABRUNNER_GPU", "0")), help="쓸 GPU 번호")
ap.add_argument("--host", default="127.0.0.1", help="웹 서버가 받을 주소 (기본: 이 서버 안에서만)")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--height", type=int, default=540)
ap.add_argument("--fps", type=float, default=30.0, help="시뮬레이션과 그림의 목표 주기 (Hz)")
ap.add_argument("--quality", type=int, default=80, help="JPEG 품질 (1~100)")
ap.add_argument("--minutes", type=float, default=0.0, help="이 시간이 지나면 스스로 끝낸다 (0 은 계속)")
ap.add_argument("--site", default="", help="지도에서 만든 환경의 이름이나 폴더 (twin/sites/이름). 안 주면 시험용 배치")
ap.add_argument("--full-walls", action="store_true", help="--site 와 함께: 벽을 자르지 않은 환경(site.usda)을 쓴다")
ap.add_argument("--exp", action="store_true", help="실험용: 직접 조종 방식으로 시작, 가상 라이다와 장애물, 충돌 감지 (/api/exp/...)")
ap.add_argument("--no-video", action="store_true", help="그림을 만들지 않는다 (숫자만 필요한 실험에서 계산을 아낀다)")
ap.add_argument("--record-dir", default=os.path.join(HERE, "..", "..", "exp", "out", "video"), help="녹화 파일을 둘 폴더 (/api/exp/record)")
args, _ = ap.parse_known_args()

MAX_LIN, MAX_ANG = 0.22, 2.84            # 실제 로봇과 같은 속도 한계
CMD_TIMEOUT = 0.5                        # 직접 조종 명령이 이 시간 넘게 없으면 정지
START = (-0.5, 0.0, 0.0)                 # x, y, yaw
HOVER = 0.012                            # 로봇 모형 바닥과 지면 사이 간격 (지면 마찰 없이 미끄러지게 띄운다)
WALL_H, WALL_T = 0.45, 0.06              # 안이 보이도록 벽을 낮게 만든다
VIEWS = ("overview", "top", "follow")
LIDAR_X, LIDAR_Z = -0.032, 0.182         # 로봇 중심에서 라이다까지 (뒤로 3.2 cm, 바닥에서 18.2 cm)
LIDAR_N, LIDAR_MAX, LIDAR_EVERY, LIDAR_NOISE = 360, 12.0, 3, 0.01     # 광선 수, 최대 거리(m), 몇 걸음마다(30 Hz / 3 = 10 Hz), 잡음(m)
BODY = (-0.03, 0.075, 0.089)             # 로봇 몸체 상자: 중심의 앞뒤 위치, 길이의 절반, 폭의 절반 (m)
OBSTACLES = {                            # 실험용 장애물. 크기는 (복도 폭 방향 x, 복도 길이 방향 y, 높이)
    "box": {"shape": "box", "size": (0.5, 0.5, 0.7), "color": (0.85, 0.22, 0.16)},
    "person": {"shape": "cyl", "r": 0.2, "h": 1.6, "color": (0.92, 0.72, 0.08)},
    "barrier": {"shape": "box", "size": (2.3, 0.4, 0.7), "color": (0.85, 0.22, 0.16)},
    "cart": {"shape": "box", "size": (1.4, 0.6, 0.7), "color": (0.85, 0.22, 0.16)},
}


def log(msg):
    print(f"[twin] {msg}", flush=True)


def world_boxes():
    """장면의 상자들: 이름, 종류, x0, y0, x1, y1, 높이. 웹 콘솔의 2D 시뮬레이션(FakeLink._world)과 같은 배치."""
    t = WALL_T / 2
    boxes = []

    def wall(name, x0, y0, x1, y1):
        boxes.append({"name": name, "kind": "wall", "x0": min(x0, x1) - t, "y0": min(y0, y1) - t,
                      "x1": max(x0, x1) + t, "y1": max(y0, y1) + t, "h": WALL_H})

    wall("wall_south", -2.0, -1.5, 6.0, -1.5)
    wall("wall_north", -2.0, 1.5, 6.0, 1.5)
    wall("wall_west", -2.0, -1.5, -2.0, 1.5)
    wall("wall_east", 6.0, -1.5, 6.0, 1.5)
    wall("wall_mid_south", 2.0, -1.5, 2.0, -0.45)          # 두 방 사이 벽, 가운데 0.9 m 가 문
    wall("wall_mid_north", 2.0, 0.45, 2.0, 1.5)
    boxes.append({"name": "desk_a", "kind": "desk", "x0": -1.6, "y0": 0.65, "x1": -0.8, "y1": 1.15, "h": 0.72})
    boxes.append({"name": "desk_b", "kind": "desk", "x0": 4.4, "y0": -1.05, "x1": 5.2, "y1": -0.55, "h": 0.72})
    boxes.append({"name": "chair", "kind": "chair", "x0": 0.75, "y0": -0.85, "x1": 1.05, "y1": -0.55, "h": 0.45})
    return boxes


COLORS = {"wall": (0.62, 0.62, 0.60), "desk": (0.50, 0.40, 0.30), "chair": (0.10, 0.42, 0.46)}
PATROL = [(1.2, 0.0), (2.0, 0.0), (3.2, 0.0), (4.8, 0.3), (5.2, 0.9), (3.4, 0.9), (2.7, 0.0), (2.0, 0.0),
          (1.2, 0.0), (-0.3, -0.9), (-1.5, -0.9), (-1.5, 0.2), (-0.5, 0.0)]
HFOV, VFOV = math.radians(60.0), 2 * math.atan(math.tan(math.radians(30.0)) * 9.0 / 16.0)     # 카메라 화각 (가로, 세로)


def load_site(name):
    """지도에서 만든 환경을 읽는다 (twin/build_site.sh 의 결과). 없으면 까닭을 알리고 None."""
    d = name if os.path.isdir(name) else os.path.join(HERE, "..", "..", "twin", "sites", name)
    d = os.path.abspath(d)
    usd = os.path.join(d, "site.usda" if args.full_walls else "site_cut.usda")
    try:
        with open(os.path.join(d, "model.json"), encoding="utf-8") as f:
            model = json.load(f)
    except (OSError, ValueError) as e:
        log(f"환경을 읽지 못했습니다: {d} ({e}). 먼저 bash twin/build_site.sh {os.path.basename(d)} 로 만드세요.")
        return None
    if not os.path.isfile(usd) or len(model.get("route", [])) < 2:
        log(f"환경 파일이 없거나 경로가 비었습니다: {usd}. bash twin/build_site.sh {os.path.basename(d)} 로 다시 만드세요.")
        return None
    return {"dir": d, "usd": usd, "model": model}


def fit_camera(points, ux, uy, pitch_deg):
    """points(x, y, z)가 모두 화면에 들어오는 가장 가까운 비스듬한 카메라 자리를 찾는다. 화면의 위쪽이 지도의 (ux, uy) 방향이 된다."""
    p = math.radians(pitch_deg)
    f = (ux * math.cos(p), uy * math.cos(p), -math.sin(p))                 # 보는 방향
    r = (uy, -ux, 0.0)                                                     # 화면 오른쪽
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
    th, tv = math.tan(HFOV / 2) * 0.95, math.tan(VFOV / 2) * 0.93
    cx, cy = sum(q[0] for q in points) / len(points), sum(q[1] for q in points) / len(points)
    span = max(abs((q[0] - cx) * ux + (q[1] - cy) * uy) for q in points) or 1.0

    def fits(tx, ty, d):
        e = (tx - f[0] * d, ty - f[1] * d, -f[2] * d)
        for q in points:
            v = (q[0] - e[0], q[1] - e[1], q[2] - e[2])
            z = v[0] * f[0] + v[1] * f[1] + v[2] * f[2]
            if z <= 0.1 or abs(v[0] * r[0] + v[1] * r[1]) > z * th or abs(v[0] * u[0] + v[1] * u[1] + v[2] * u[2]) > z * tv:
                return False
        return True

    best = None
    for i in range(-10, 11):                                               # 보는 점을 앞뒤로 옮겨 가며 가장 가까이 갈 수 있는 자리를 고른다
        tx, ty = cx + ux * span * i * 0.06, cy + uy * span * i * 0.06
        lo, hi = 0.5, 400.0
        if not fits(tx, ty, hi):
            continue
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if fits(tx, ty, mid) else (mid, hi)
        if best is None or hi < best[0]:
            best = (hi, tx, ty)
    d, tx, ty = best
    return (tx - f[0] * d, ty - f[1] * d, -f[2] * d), (tx, ty, 0.0), (0.0, 0.0, 1.0)


def site_views(model):
    """환경 크기에 맞춘 카메라 자리: 이름 → (눈, 보는 점, 화면의 위쪽). 화면 방향은 model 의 view_rotate_deg 를 따른다."""
    rho = math.radians(model.get("view_rotate_deg", 0))
    ux, uy = math.sin(rho), math.cos(rho)               # 화면에서 위가 되는 지도 방향
    b = model["bounds"]
    top = model.get("wall_height_m", 2.6) if args.full_walls else model.get("cut_height_m", 0.6)

    def box(x0, y0, x1, y1):
        return [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (0.0, top)]

    xs, ys = [q[0] for q in model["route"]], [q[1] for q in model["route"]]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = b[2] - b[0] + 1.0, b[3] - b[1] + 1.0
    ext_r, ext_u = abs(uy) * w + abs(ux) * h, abs(ux) * w + abs(uy) * h
    top_h = max(ext_u / (2 * math.tan(VFOV / 2)), ext_r / (2 * math.tan(HFOV / 2))) + top
    return {"overview": fit_camera(box(b[0] - 0.3, b[1] - 0.3, b[2] + 0.3, b[3] + 0.3), ux, uy, 52.0),
            "route": fit_camera(box(min(xs) - 1.6, min(ys) - 1.6, max(xs) + 1.6, max(ys) + 1.6), ux, uy, 52.0),
            "top": ((cx, cy, top_h), (cx, cy, 0.0), (ux, uy, 0.0))}


SITE = None
if args.site:
    SITE = load_site(args.site)
    if SITE is None:
        sys.exit(2)
    _r = SITE["model"]["route"]
    PATROL = [tuple(p) for p in _r[1:] + _r[-2::-1]]    # 실제 주행 경로를 따라 갔다가 같은 길로 돌아온다
    START = (_r[0][0], _r[0][1], math.atan2(_r[1][1] - _r[0][1], _r[1][0] - _r[0][0]))
    VIEWS = ("overview", "route", "top", "follow", "chase")
    SITE_VIEWS = site_views(SITE["model"])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lim):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(-lim, min(lim, v))


def patrol_cmd(x, y, yaw, idx):
    """순찰: 다음 지점을 향해 간다. (v, w, 다음 지점 번호)"""
    wx, wy = PATROL[idx]
    dx, dy = wx - x, wy - y
    if math.hypot(dx, dy) < 0.12:
        idx = (idx + 1) % len(PATROL)
        wx, wy = PATROL[idx]
        dx, dy = wx - x, wy - y
    err = wrap(math.atan2(dy, dx) - yaw)
    w = clamp(2.5 * err, 1.5)
    v = MAX_LIN * max(0.0, math.cos(err)) if abs(err) < 1.0 else 0.0      # 많이 틀어져 있으면 제자리에서 먼저 돈다
    return v, w, idx


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """eye 에서 target 을 보는 카메라의 방향 (wxyz). USD 카메라는 -Z 쪽을 보고 +Y 가 위다."""
    f = [target[i] - eye[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in f)) or 1.0
    f = [c / n for c in f]
    r = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]]
    n = math.sqrt(sum(c * c for c in r)) or 1.0
    r = [c / n for c in r]
    u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
    m = [[r[0], u[0], -f[0]], [r[1], u[1], -f[1]], [r[2], u[2], -f[2]]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    return q


def camera_pose(view, x, y, yaw):
    """보기 방식에 따른 카메라 위치와 바라보는 점, 화면의 위쪽 방향."""
    if SITE is not None and view in SITE_VIEWS:
        return SITE_VIEWS[view]
    if view == "top":
        return (2.0, 0.0, 9.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    if view == "follow":
        c, s = math.cos(yaw), math.sin(yaw)
        return (x - 1.3 * c, y - 1.3 * s, 0.9), (x + 0.6 * c, y + 0.6 * s, 0.1), (0.0, 0.0, 1.0)
    if view == "chase":                      # 뒤에서 조금 높이, 멀리 앞을 본다 (앞의 장애물과 복도가 함께 보인다. 녹화용)
        c, s = math.cos(yaw), math.sin(yaw)
        return (x - 2.4 * c, y - 2.4 * s, 1.25), (x + 2.0 * c, y + 2.0 * s, 0.0), (0.0, 0.0, 1.0)
    return (2.0, -5.5, 6.0), (2.0, 0.2, 0.0), (0.0, 0.0, 1.0)


class Hub:
    """시뮬레이션 루프와 웹 서버가 주고받는 것. 그림과 상태는 루프가 쓰고, 명령은 웹 서버가 쓴다."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame_id = 0
        self.jpeg = b""
        self.meta = {}                    # 그림에 딸린 값 (찍은 시각 등)
        self.state = {}
        self.mode = "patrol"
        self.view = "overview"
        self.cmd = (0.0, 0.0)
        self.cmd_t = 0.0
        self.reset = False
        self.running = True
        self.viewers = 0                  # 그림을 받아 가는 연결 수 (참고용)
        self.exp_setup = None             # 실험: 새 배치 요청 (루프가 가져가 적용한다)
        self.record = None                # 실험: 녹화 요청 (루프가 가져간다) {"name", "view"} 또는 {"stop": True}
        self.recording = ""               # 지금 녹화 중인 파일 (없으면 빈 글)
        self.exp = {}                     # 실험: 라이다, 닿은 것, 장애물
        self.mirror = None                # 실험: 비추기 요청 (루프가 가져간다. 가져가기 전에 온 것끼리는 합친다)

    def publish(self, jpeg, meta, state):
        with self.cond:
            if jpeg is not None:
                self.frame_id += 1
                self.jpeg = jpeg
                self.meta = dict(meta, frame=self.frame_id)
            self.state = dict(state, frame=self.frame_id)
            self.cond.notify_all()

    def wait_frame(self, after, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id > after or not self.running, timeout=timeout)
            if self.frame_id > after:
                return self.frame_id, self.jpeg, dict(self.meta)
        return None


HUB = Hub()
if args.exp:
    HUB.mode = "manual"


def site_for_page():
    """페이지가 2D 지도를 그리는 데 쓰는 환경 정보. 시험용 배치면 None."""
    if SITE is None:
        return None
    m = SITE["model"]
    shown = ("floor_corridor", "floor_room", "floor_unknown", "wall", "wall_assumed", "leaf", "panel", "object", "scanned")
    return {"name": m["name"], "title": m.get("title", m["name"]), "bounds": m["bounds"], "view_rotate_deg": m.get("view_rotate_deg", 0),
            "walls": "full" if args.full_walls else f"cut {m.get('cut_height_m', 0.6):g} m",
            "polys": [{"kind": p["kind"], "poly": p["poly"]} for p in m["prims"] if p["kind"] in shown and "poly" in p],
            "circles": [{"kind": p["kind"], "c": p["c"], "r": p["r"]} for p in m["prims"] if p["kind"] in shown and "r" in p],
            "places": m.get("places", []), "spaces": m.get("spaces", [])}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LabRunnerTwinTest"

    def log_message(self, *a):            # 요청마다 로그를 찍지 않는다
        pass

    def _send(self, code, body=b"", ctype="application/json; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/":
                with open(PAGE, "rb") as f:
                    body = f.read()
                hold = q.get("shot", [""])[0]
                if hold.isdigit():        # 화면 캡처용: 그림이 그려질 때까지 페이지 읽기 완료를 늦춘다
                    body = body.replace(b"</body>", b'<img src="/api/hold?ms=%d" hidden></body>' % min(int(hold), 20000))
                self._send(200, body, "text/html; charset=utf-8")
            elif u.path == "/frame.jpg":
                after = int(q.get("after", ["0"])[0]) if q.get("after", ["0"])[0].lstrip("-").isdigit() else 0
                got = HUB.wait_frame(after)
                if got is None:
                    self._send(204)
                    return
                fid, jpeg, meta = got
                self._send(200, jpeg, "image/jpeg", {
                    "X-Frame": fid, "X-Capture-Ms": meta.get("capture_ms", 0), "X-Sim-Time": meta.get("sim_time", 0),
                    "X-Render-Ms": meta.get("render_ms", 0), "X-Encode-Ms": meta.get("encode_ms", 0)})
            elif u.path == "/stream.mjpg":
                self._mjpeg()
            elif u.path == "/api/stream":
                self._sse()
            elif u.path == "/api/state":
                with HUB.cond:
                    st = dict(HUB.state)
                self._json(st)
            elif u.path == "/api/world":
                self._json({"boxes": [] if SITE else world_boxes(), "patrol": PATROL, "start": START, "site": site_for_page(),
                            "robot": {"front": 0.045, "rear": 0.105, "half_w": 0.089},
                            "limits": {"v": MAX_LIN, "w": MAX_ANG}, "views": VIEWS,
                            "video": {"width": args.width, "height": args.height, "fps": args.fps, "quality": args.quality}})
            elif u.path == "/api/exp/obs" and args.exp:
                with HUB.cond:
                    ob = dict(HUB.exp, robot=HUB.state.get("robot"), sim_time=HUB.state.get("sim_time"), rtf=HUB.state.get("rtf"),
                              t_ms=HUB.state.get("t_ms"), recording=HUB.recording)
                self._json(ob)
            elif u.path == "/api/time":
                self._json({"t_ms": time.time() * 1000.0})
            elif u.path == "/api/hold":
                ms = q.get("ms", ["0"])[0]
                time.sleep(min(int(ms), 20000) / 1000.0 if ms.isdigit() else 0.0)
                self._send(200, b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,"
                                b"\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;", "image/gif")
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            data = json.loads(self.rfile.read(n) or b"{}") if 0 < n < 10000 else {}
            if not isinstance(data, dict):
                data = {}
        except (ValueError, OSError):
            self._json({"error": "bad request"}, 400)
            return
        try:
            if u.path == "/api/mode" and data.get("mode") in ("patrol", "manual"):
                with HUB.cond:
                    HUB.mode, HUB.cmd, HUB.cmd_t = data["mode"], (0.0, 0.0), 0.0
                self._json({"ok": True, "mode": data["mode"]})
            elif u.path == "/api/cmd":
                with HUB.cond:
                    HUB.cmd = (clamp(data.get("v"), MAX_LIN), clamp(data.get("w"), MAX_ANG))
                    HUB.cmd_t = time.monotonic()
                self._json({"ok": True})
            elif u.path == "/api/view" and data.get("view") in VIEWS:
                with HUB.cond:
                    HUB.view = data["view"]
                self._json({"ok": True, "view": data["view"]})
            elif u.path == "/api/reset":
                with HUB.cond:
                    HUB.reset = True
                self._json({"ok": True})
            elif u.path == "/api/exp/setup" and args.exp:
                with HUB.cond:
                    HUB.exp_setup = data
                    HUB.mode, HUB.cmd, HUB.cmd_t = "manual", (0.0, 0.0), 0.0
                self._json({"ok": True})
            elif u.path == "/api/exp/mirror" and args.exp:
                with HUB.cond:
                    HUB.mirror = dict(HUB.mirror or {}, **data)
                self._json({"ok": True})
            elif u.path == "/api/exp/record" and args.exp:
                if args.no_video:
                    self._json({"error": "그림을 만들지 않는 방식(--no-video)으로 켜져 있다"}, 400)
                    return
                with HUB.cond:
                    HUB.record = data
                    if data.get("view") in VIEWS:
                        HUB.view = data["view"]
                self._json({"ok": True})
            else:
                self._json({"error": "bad request"}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _mjpeg(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        last = 0
        with HUB.cond:
            HUB.viewers += 1
        try:
            while HUB.running:
                got = HUB.wait_frame(last)
                if got is None:
                    continue
                last, jpeg, _meta = got
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with HUB.cond:
                HUB.viewers -= 1

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            while HUB.running:
                with HUB.cond:
                    st = dict(HUB.state)
                self.wfile.write(b"data: " + json.dumps(st, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                time.sleep(1.0 / 15.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    if not os.path.isfile(PAGE):
        log(f"페이지 파일이 없습니다: {PAGE}")
        return 2
    try:                                   # Isaac Sim 을 켜기 전에 포트부터 잡는다 (이미 쓰이고 있으면 바로 알린다)
        server = Server((args.host, args.port), Handler)
    except OSError as e:
        log(f"포트 {args.port} 를 열 수 없습니다: {e}. 이미 켜져 있거나 다른 프로그램이 쓰고 있습니다 (--port 로 바꿀 수 있다).")
        return 2
    threading.Thread(target=server.serve_forever, daemon=True).start()

    log(f"Isaac Sim 을 켭니다 (GPU {args.gpu}, {args.width}x{args.height}, {args.fps:g} Hz). 30초쯤 걸립니다.")
    from isaacsim import SimulationApp

    from isaac_app import app_config, telemetry_state

    app = SimulationApp(app_config(gpu=args.gpu, width=args.width, height=args.height))
    tel = telemetry_state()
    log("NVIDIA 로의 사용 통계 전송: " + ("끔" if tel["off"] else f"켜져 있음 {tel['values']}"))
    rc = 1
    try:
        rc = run(app)
    except Exception:
        import traceback
        log("오류로 끝납니다:\n" + traceback.format_exc())
    finally:
        HUB.running = False
        with HUB.cond:
            HUB.cond.notify_all()
        server.shutdown()
        try:
            import isaacsim.core.experimental.utils.app as app_utils
            app_utils.stop()
        except Exception:
            pass
        app.close(exit_code=rc)
    return rc


def run(app):
    import cv2
    import numpy as np
    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.objects import Cube, Cylinder, DistantLight, DomeLight, GroundPlane
    from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    def as_np(x):
        return np.asarray(x.numpy() if hasattr(x, "numpy") else x)

    # ── 장면 ──
    stage_utils.create_new_stage()
    stage_utils.set_stage_units(meters_per_unit=1.0)
    # 한 번 갱신할 때 흐르는 시뮬레이션 시간을 1/fps 로 맞춘다. 기본값은 1/60 이라, 이 줄이 없으면 30 Hz 로 돌 때 절반 속도가 된다.
    # 물리 쪽 시간 간격(아래 setup_simulation)과 같은 값이어야 하고, 카메라를 만들기 전에 정해야 한다.
    RenderingManager.set_dt(1.0 / args.fps)
    if SITE is None:
        GroundPlane("/World/GroundPlane", positions=[0, 0, 0])
    # 빛을 비스듬히 준다 (X 축으로 35도, Y 축으로 25도 기울임). 똑바로 내리쬐면 위에서 보는 카메라에 바닥과 윗면이 번들거려 색이 날아간다.
    ax, ay = math.radians(35.0) / 2, math.radians(25.0) / 2
    sun = [math.cos(ay) * math.cos(ax), math.cos(ay) * math.sin(ax), math.sin(ay) * math.cos(ax), -math.sin(ay) * math.sin(ax)]
    DistantLight("/World/DistantLight", orientations=sun).set_intensities(2600)
    DomeLight("/World/DomeLight").set_intensities(120)       # 옆면이 까맣게 보이지 않을 만큼만 주변광을 준다 (세면 화면이 뿌옇게 뜬다)
    if SITE is not None:
        # 지도에서 만든 환경. 바닥, 벽, 문짝, 가구 상자와 그 충돌체가 USD 안에 들어 있다. 좌표는 지도 좌표 그대로다.
        stage_utils.add_reference_to_stage(usd_path=SITE["usd"], path="/World/Site")
        log(f"환경을 불러왔습니다: {SITE['model'].get('title', SITE['model']['name'])}  ({os.path.basename(SITE['usd'])}, "
            f"상자 {len(SITE['model']['prims'])}개, 순찰 지점 {len(PATROL)}개)")
    else:
        boxes = world_boxes()
        paths = [f"/World/env/{b['name']}" for b in boxes]
        stage_utils.define_prim("/World/env", "Xform")
        Cube(paths=paths, sizes=1.0,
             positions=[[(b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, b["h"] / 2] for b in boxes],
             scales=[[b["x1"] - b["x0"], b["y1"] - b["y0"], b["h"]] for b in boxes],
             colors=[COLORS[b["kind"]] for b in boxes])
        GeomPrim(paths=paths, apply_collision_apis=True)      # 움직이지 않는 충돌체

    # 로봇 모형: 몸체 상자 + 라이다 원통 + 앞쪽 표시(주황). 원점은 실제 로봇처럼 바퀴 축의 가운데다.
    stage_utils.define_prim("/World/robot", "Xform")
    Cube(paths="/World/robot/body", sizes=1.0, translations=[-0.03, 0.0, 0.08], scales=[0.15, 0.178, 0.16], colors=[0.07, 0.08, 0.11])
    Cylinder(paths="/World/robot/lidar", radii=0.035, heights=0.04, axes="Z", translations=[-0.032, 0.0, 0.18], colors=[0.05, 0.25, 0.80])
    Cube(paths="/World/robot/front", sizes=1.0, translations=[0.02, 0.0, 0.163], scales=[0.05, 0.178, 0.006], colors=[1.0, 0.16, 0.0])
    # 실험에서는 몸체만 충돌체로 둔다 (라이다 원통이 충돌체면 그 안에서 쏘는 가상 라이다 광선이 자기 몸에 맞는다)
    GeomPrim(paths=["/World/robot/body"] + ([] if args.exp else ["/World/robot/lidar"]), apply_collision_apis=True)
    robot = RigidPrim(paths="/World/robot", positions=[START[0], START[1], HOVER], masses=[1.0], reset_xform_op_properties=True)
    # 실험용 장애물: 무거운 몸체로 만들어 로봇과 부딪혀도 밀리지 않게 하고, 쓰지 않을 때는 멀리 둔다
    obs_body, obs_state = {}, {}
    if args.exp:
        stage_utils.define_prim("/World/obs", "Xform")
        for i, (name, o) in enumerate(OBSTACLES.items()):
            base = f"/World/obs/{name}"
            stage_utils.define_prim(base, "Xform")
            if o["shape"] == "box":
                Cube(paths=base + "/geom", sizes=1.0, translations=[0.0, 0.0, o["size"][2] / 2], scales=list(o["size"]), colors=list(o["color"]))
            else:
                Cylinder(paths=base + "/geom", radii=o["r"], heights=o["h"], axes="Z", translations=[0.0, 0.0, o["h"] / 2], colors=list(o["color"]))
            GeomPrim(paths=[base + "/geom"], apply_collision_apis=True)
            park = (40.0 + 4.0 * i, 40.0)
            obs_body[name] = RigidPrim(paths=base, positions=[park[0], park[1], HOVER], masses=[500.0], reset_xform_op_properties=True)
            obs_state[name] = {"park": park, "active": False, "vel": (0.0, 0.0), "moving": False, "trigger": None, "travel": 0.0, "moved": 0.0}
    # 비추기용 상자: 실제 주행에서 트윈에 넣은 물체를 보인다. 충돌체가 아니다 (보이기만 한다). 쓰지 않을 때는 멀리 둔다
    MIRROR_N, MIRROR_H = 6, 0.5
    mirror_box = []
    if args.exp:
        stage_utils.define_prim("/World/mirror", "Xform")
        for i in range(MIRROR_N):
            mirror_box.append(Cube(paths=f"/World/mirror/thing_{i}", sizes=1.0, positions=[40.0 + 3.0 * i, 60.0, -5.0], scales=[0.5, 0.5, MIRROR_H],
                                   colors=[1.0, 0.16, 0.0]))          # 로봇의 앞 표시와 같은 주황. 치워 둘 때는 바닥 아래에 둔다 (화면에 보이지 않게)
    SimulationManager.setup_simulation(dt=1.0 / args.fps, device="cpu")

    eye, target, up = camera_pose("overview", *START)
    cam = sensor = None
    if not args.no_video:
        cam = RtxCamera("/World/camera", tick_rate=args.fps, translations=np.array(eye), orientations=np.array(look_at_quat(eye, target, up)))
        cam.camera.set_focal_lengths(1.8)                     # 이 함수의 단위는 USD 값의 1/10 이다. 1.8 → 수평 화각 약 60도
        cam.camera.set_clipping_ranges(0.05, 200.0)
        sensor = CameraSensor(cam, resolution=(args.height, args.width), annotators=["rgb"])
    app.update()
    app_utils.play()
    app.update()
    robot.set_enabled_gravities([False])                      # 지면에서 살짝 띄운 채로 둔다. 지면 마찰이 속도를 깎지 않게 한다
    for b in obs_body.values():
        b.set_enabled_gravities([False])

    def robot_pose():
        pos, quat = robot.get_world_poses()
        p, q = as_np(pos).reshape(-1, 3)[0], as_np(quat).reshape(-1, 4)[0]
        yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
        return float(p[0]), float(p[1]), float(p[2]), yaw

    def place(body, x, y, yaw):
        body.set_world_poses(positions=[[x, y, HOVER]], orientations=[[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])
        body.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])

    def teleport(x, y, yaw):
        place(robot, x, y, yaw)

    if args.exp:
        import carb
        from omni.physx import get_physx_scene_query_interface

        query = get_physx_scene_query_interface()
        noise = np.random.default_rng(0)
        ray_cs = [(math.cos(2 * math.pi * i / LIDAR_N), math.sin(2 * math.pi * i / LIDAR_N)) for i in range(LIDAR_N)]

    def lidar(x, y, yaw):
        """가상 라이다 한 바퀴: 로봇의 앞(0도)부터 반시계 방향으로 1도씩. 맞은 것이 없으면 0 (실제 라이다와 같다)."""
        c, s = math.cos(yaw), math.sin(yaw)
        o = carb.Float3(x + LIDAR_X * c, y + LIDAR_X * s, LIDAR_Z)
        out = np.zeros(LIDAR_N)
        for i, (rc, rs) in enumerate(ray_cs):
            hit = query.raycast_closest(o, carb.Float3(c * rc - s * rs, s * rc + c * rs, 0.0), LIDAR_MAX)
            if hit and hit.get("hit"):
                out[i] = hit["distance"]
        ok = out > 0
        out[ok] += noise.normal(0.0, LIDAR_NOISE, int(ok.sum()))
        return out

    def touching(x, y, yaw):
        """로봇 몸체(1 cm 부풀림)에 닿아 있는 것의 이름들. 바닥과 로봇 자신은 뺀다."""
        found = []

        def report(h):
            who = h.rigid_body or h.collision
            if not who.startswith("/World/robot") and "/Floors/" not in h.collision:
                found.append(who)
            return True

        c, s = math.cos(yaw), math.sin(yaw)
        query.overlap_box(carb.Float3(BODY[1] + 0.01, BODY[2] + 0.01, 0.06), carb.Float3(x + BODY[0] * c, y + BODY[0] * s, HOVER + 0.08),
                          carb.Float4(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), report, False)
        return found

    teleport(*START)                                          # 중력을 끄기 전에 내려앉은 만큼 다시 올린다
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.append(1))

    dt = 1.0 / args.fps
    v_now = w_now = 0.0
    wp_idx = 0
    cam_eye, cam_tgt = list(eye), list(target)
    view_now = "overview"
    t_start = time.monotonic()
    next_t = time.perf_counter()
    win = []                                   # (벽시계, 시뮬레이션 시각) 최근 2초
    stat = {"render_ms": 0.0, "encode_ms": 0.0, "kb": 0.0, "n": 0, "t": time.monotonic()}
    frames_out = 0
    exp_id, step_n, scan_seq, touch_now, touches, lidar_ms = 0, 0, 0, False, [], 0.0
    mirror_on, mirror_pose = False, None       # 비추기: 켜져 있는가, 로봇 모형이 따라갈 자리

    def mirror_things(things):
        """트윈에 넣은 물체를 상자로 세운다 (남는 상자는 멀리 치운다)."""
        for i, bx in enumerate(mirror_box):
            t = things[i] if i < len(things) else None
            if t is None:
                bx.set_world_poses(positions=[[40.0 + 3.0 * i, 60.0, -5.0]])
                continue
            yaw_t = math.radians(float(t.get("yaw_deg", 90.0)))
            sx, sy = (max(0.05, min(5.0, float(v))) for v in t["size"][:2])
            bx.set_local_scales(scales=[[sx, sy, MIRROR_H]])
            bx.set_world_poses(positions=[[float(t["xy"][0]), float(t["xy"][1]), MIRROR_H / 2]], orientations=[[math.cos(yaw_t / 2), 0.0, 0.0, math.sin(yaw_t / 2)]])
    rec = None                                 # 녹화 중이면 {"proc", "queue", "thread", "path", "times"}

    def rec_stop():
        nonlocal rec
        if rec is None:
            return
        rec["queue"].put(None)
        rec["thread"].join(timeout=60)
        with open(rec["path"][:-4] + ".frames.json", "w", encoding="utf-8") as f:
            json.dump({"fps": args.fps, "width": args.width, "height": args.height, "sim_time": rec["times"]}, f)
        log(f"녹화를 끝냈습니다: {rec['path']} ({len(rec['times'])}장, {len(rec['times']) / args.fps:.1f}초)")
        rec = None
        with HUB.cond:
            HUB.recording = ""

    def rec_start(name):
        nonlocal rec
        rec_stop()
        import queue
        import shutil
        import subprocess
        ffmpeg = os.environ.get("LABRUNNER_FFMPEG") or shutil.which("ffmpeg") or os.path.expanduser("~/miniconda3/envs/labrunner_ros/bin/ffmpeg")
        safe = "".join(ch for ch in os.path.basename(str(name)) if ch.isalnum() or ch in "-_.") or "record"
        os.makedirs(args.record_dir, exist_ok=True)
        path = os.path.abspath(os.path.join(args.record_dir, safe + ".mp4"))
        try:
            proc = subprocess.Popen([ffmpeg, "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", f"{args.fps:g}", "-c:v", "mjpeg", "-i", "-",
                                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                                    stdin=subprocess.PIPE)
        except OSError as e:
            log(f"녹화를 시작하지 못했습니다 (ffmpeg: {ffmpeg}): {e}")
            return
        q = queue.Queue()

        def pump():
            while True:
                item = q.get()
                if item is None:
                    break
                try:
                    proc.stdin.write(item)
                except OSError:
                    break
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.wait(timeout=120)

        th = threading.Thread(target=pump, daemon=True)
        th.start()
        rec = {"proc": proc, "queue": q, "thread": th, "path": path, "times": []}
        with HUB.cond:
            HUB.recording = path
        log(f"녹화를 시작합니다: {path}")

    encode_params = [cv2.IMWRITE_JPEG_QUALITY, max(1, min(100, args.quality))]
    log(f"준비됐습니다. 페이지: http://{args.host}:{args.port}/   (다른 PC 에서는 SSH 포트 전달 후 http://localhost:{args.port}/)")

    while not stop and app.is_running():
        if args.minutes and time.monotonic() - t_start > args.minutes * 60.0:
            log(f"{args.minutes:g}분이 지나 끝냅니다.")
            break
        with HUB.cond:
            mode, view, cmd, cmd_t = HUB.mode, HUB.view, HUB.cmd, HUB.cmd_t
            do_reset, HUB.reset = HUB.reset, False
            rec_req, HUB.record = HUB.record, None
        if rec_req is not None:
            if rec_req.get("stop"):
                rec_stop()
            elif rec_req.get("name"):
                rec_start(rec_req["name"])
        x, y, z, yaw = robot_pose()
        if do_reset:
            teleport(*START)
            x, y, yaw = START
            v_now = w_now = 0.0
            wp_idx = 0
        if args.exp:
            with HUB.cond:
                setup, HUB.exp_setup = HUB.exp_setup, None
            with HUB.cond:
                mreq, HUB.mirror = HUB.mirror, None
            if mreq is not None and setup is None:             # 비추기: 실제 로봇의 자리와 트윈에 넣은 물체를 받았다
                try:
                    if mreq.get("off"):
                        if mirror_on:
                            mirror_things([])
                            log("비추기를 끝냅니다.")
                        mirror_on, mirror_pose = False, None
                    else:
                        if not mirror_on:                      # 들어갈 때: 실험용 장애물을 치운다
                            for name, st in obs_state.items():
                                st.update(active=False, moving=False, trigger=None, vel=(0.0, 0.0), travel=0.0, moved=0.0)
                                place(obs_body[name], st["park"][0], st["park"][1], 0.0)
                            mirror_on = True
                            log("비추기를 시작합니다: 로봇 모형이 받은 자리를 따라가고, 트윈에 넣은 물체를 주황 상자로 보입니다.")
                        if mreq.get("pose"):
                            first = mirror_pose is None
                            mirror_pose = [float(v) for v in mreq["pose"]][:3]
                            if first or math.hypot(mirror_pose[0] - x, mirror_pose[1] - y) > 1.0:      # 처음이거나 멀리 옮겨졌으면 바로 놓는다
                                teleport(*mirror_pose)
                                x, y, yaw = mirror_pose
                        if isinstance(mreq.get("things"), list):
                            mirror_things(mreq["things"])
                except (TypeError, ValueError, KeyError, IndexError) as e:
                    log(f"비추기 요청을 읽지 못했습니다: {e}")
            if setup is not None:                              # 새 배치: 로봇을 옮기고, 장애물을 모두 치운 뒤 요청한 것만 놓는다
                try:
                    if mirror_on:                              # 실험 배치가 오면 비추기는 끝난다
                        mirror_things([])
                        mirror_on, mirror_pose = False, None
                    keep = bool(setup.get("keep_robot"))
                    if not keep:
                        r = [float(v) for v in (setup.get("robot") or START)][:3]
                        teleport(*r)
                        x, y, yaw = r
                        v_now = w_now = 0.0
                    for name, st in obs_state.items():
                        st.update(active=False, moving=False, trigger=None, vel=(0.0, 0.0), travel=0.0, moved=0.0)
                        place(obs_body[name], st["park"][0], st["park"][1], 0.0)
                    for o in setup.get("obstacles") or []:
                        st = obs_state.get(o.get("id"))
                        if st is None:
                            continue
                        vel = tuple(float(v) for v in (o.get("vel") or (0.0, 0.0)))[:2]
                        place(obs_body[o["id"]], float(o["pos"][0]), float(o["pos"][1]), math.radians(float(o.get("yaw_deg", 0.0))))
                        st.update(active=True, vel=vel, trigger=o.get("trigger"), travel=float(o.get("travel_m") or 0.0), moved=0.0,
                                  moving=any(vel) and not o.get("trigger"))
                    exp_id = exp_id + 1
                    if not keep:
                        touch_now, touches = False, []
                    log(f"실험 배치 {exp_id}: 로봇 ({x:.2f}, {y:.2f}){' 그대로' if keep else ''}, 장애물 {[o.get('id') for o in setup.get('obstacles') or []]}")
                except (TypeError, ValueError, KeyError, IndexError) as e:
                    log(f"실험 배치 요청을 읽지 못했습니다: {e}")
            for name, st in obs_state.items():                 # 장애물: 조건이 되면 움직이기 시작하고, 정한 거리를 가면 치운다
                if not st["active"]:
                    continue
                tr = st["trigger"]
                if tr and not st["moving"] and any(st["vel"]):
                    val = x if tr.get("axis") == "x" else y
                    if ("gt" in tr and val > tr["gt"]) or ("lt" in tr and val < tr["lt"]):
                        st["moving"] = True
                ovx, ovy = st["vel"] if st["moving"] else (0.0, 0.0)
                obs_body[name].set_velocities(linear_velocities=[[ovx, ovy, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
                if st["moving"]:
                    st["moved"] += math.hypot(ovx, ovy) * dt
                    if st["travel"] and st["moved"] >= st["travel"]:
                        st.update(active=False, moving=False)
                        place(obs_body[name], st["park"][0], st["park"][1], 0.0)

        # 1) 속도 명령
        if mode == "manual":
            cv, cw = cmd if (time.monotonic() - cmd_t) <= CMD_TIMEOUT else (0.0, 0.0)
        else:
            cv, cw, wp_idx = patrol_cmd(x, y, yaw, wp_idx)
        if mirror_on and mirror_pose is not None:              # 비추기: 받은 자리로 부드럽게 옮긴다 (자리는 초당 10번쯤 온다)
            k = min(1.0, dt / 0.12)
            v_now = w_now = 0.0
            place(robot, x + (mirror_pose[0] - x) * k, y + (mirror_pose[1] - y) * k, yaw + wrap(mirror_pose[2] - yaw) * k)
        else:
            k = min(1.0, dt / 0.08)                            # 모터 응답 지연 (웹 콘솔의 2D 시뮬레이션과 같은 값)
            v_now += (cv - v_now) * k
            w_now += (cw - w_now) * k
            robot.set_velocities(linear_velocities=[[v_now * math.cos(yaw), v_now * math.sin(yaw), 0.0]],
                                 angular_velocities=[[0.0, 0.0, w_now]])

        # 2) 카메라
        e, t, up = camera_pose(view, x, y, yaw)
        a = 1.0 if view != view_now or view not in ("follow", "chase") else (0.15 if view == "follow" else 0.05)   # 따라가기는 부드럽게 쫓는다
        view_now = view
        cam_eye = [cam_eye[i] + (e[i] - cam_eye[i]) * a for i in range(3)]
        cam_tgt = [cam_tgt[i] + (t[i] - cam_tgt[i]) * a for i in range(3)]
        if cam is not None:
            cam.camera.set_world_poses(positions=[cam_eye], orientations=[look_at_quat(cam_eye, cam_tgt, up)])

        # 3) 물리 한 걸음 + 렌더링
        t0 = time.perf_counter()
        app.update()
        render_ms = (time.perf_counter() - t0) * 1000.0
        capture_ms = time.time() * 1000.0
        sim_time = float(SimulationManager.get_simulation_time())

        # 4) 그림을 받아 JPEG 로 줄인다
        jpeg, encode_ms = None, 0.0
        data, _info = sensor.get_data("rgb") if sensor is not None else (None, None)
        if data is not None:
            arr = as_np(data)
            if arr.ndim == 3 and arr.size:
                t1 = time.perf_counter()
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(arr[..., :3]), cv2.COLOR_RGB2BGR), encode_params)
                encode_ms = (time.perf_counter() - t1) * 1000.0
                if ok:
                    jpeg = buf.tobytes()
                    frames_out += 1
                    if rec is not None:
                        rec["queue"].put(jpeg)
                        rec["times"].append(round(sim_time, 4))

        # 5) 상태를 내보낸다
        now = time.monotonic()
        win.append((now, sim_time))
        while len(win) > 2 and now - win[0][0] > 2.0:
            win.pop(0)
        span = win[-1][0] - win[0][0]
        loop_hz = (len(win) - 1) / span if span > 0 else 0.0
        rtf = (win[-1][1] - win[0][1]) / span if span > 0 else 0.0
        x, y, z, yaw = robot_pose()
        if args.exp:                                           # 닿은 것(걸음마다)과 가상 라이다(세 걸음마다)
            hit = touching(x, y, yaw)
            if hit and not touch_now:
                touches.append({"sim_time": round(sim_time, 3), "what": sorted(set(hit))[:3], "pos": [round(x, 3), round(y, 3)]})
            touch_now = bool(hit)
            step_n += 1
            if step_n % LIDAR_EVERY == 0:
                t1 = time.perf_counter()
                ranges = lidar(x, y, yaw)
                lidar_ms = (time.perf_counter() - t1) * 1000.0
                scan_seq += 1
                truth = {}
                for name, st in obs_state.items():
                    if st["active"]:
                        op = as_np(obs_body[name].get_world_poses()[0]).reshape(-1, 3)[0]
                        truth[name] = {"pos": [round(float(op[0]), 3), round(float(op[1]), 3)], "moving": bool(st["moving"]),
                                       "vel": list(st["vel"]) if st["moving"] else [0.0, 0.0]}
                with HUB.cond:
                    HUB.exp = {"setup": exp_id, "touching": touch_now, "touches": list(touches), "obstacles": truth, "lidar_ms": round(lidar_ms, 2), "mirror": mirror_on,
                               "scan": {"seq": scan_seq, "sim_time": round(sim_time, 3), "pose": [round(x, 4), round(y, 4), round(yaw, 4)],
                                        "ranges": [round(float(v), 3) for v in ranges]}}
        state = {"t_ms": capture_ms, "sim_time": round(sim_time, 3), "rtf": round(rtf, 3), "loop_hz": round(loop_hz, 1),
                 "render_ms": round(render_ms, 1), "encode_ms": round(encode_ms, 1),
                 "jpeg_kb": round(len(jpeg) / 1024.0, 1) if jpeg else 0.0,
                 "robot": {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4), "yaw": round(yaw, 4),
                           "v": round(v_now, 3), "w": round(w_now, 3)},
                 "mode": mode, "view": view, "waypoint": wp_idx, "uptime": round(now - t_start, 1),
                 "video": {"width": args.width, "height": args.height, "fps": args.fps}}
        HUB.publish(jpeg, {"capture_ms": round(capture_ms, 1), "sim_time": round(sim_time, 3),
                           "render_ms": round(render_ms, 1), "encode_ms": round(encode_ms, 1)}, state)

        stat["render_ms"] += render_ms
        stat["encode_ms"] += encode_ms
        stat["kb"] += len(jpeg) / 1024.0 if jpeg else 0.0
        stat["n"] += 1
        if now - stat["t"] >= 10.0:
            n = stat["n"]
            log(f"루프 {loop_hz:.1f} Hz, 실시간 배율 {rtf:.2f}, 렌더링 {stat['render_ms'] / n:.1f} ms, JPEG {stat['encode_ms'] / n:.1f} ms, "
                f"그림 {stat['kb'] / n:.0f} KB, 로봇 ({x:.2f}, {y:.2f}), 방식 {mode}/{view}")
            stat.update(render_ms=0.0, encode_ms=0.0, kb=0.0, n=0, t=now)

        # 6) 실제 시간에 맞춘다
        next_t += dt
        slack = next_t - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        elif slack < -0.5:
            next_t = time.perf_counter()                       # 많이 밀렸으면 따라잡으려 하지 않는다
    rec_stop()
    log(f"끝냅니다. 내보낸 그림 {frames_out}장.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
