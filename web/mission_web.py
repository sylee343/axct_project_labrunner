#!/usr/bin/env python3
"""심부름 콘솔: 말 한마디를 로봇에게 시키고, 가는 것을 지도 위에서 지켜보는 웹 페이지 (서버에서 실행. axct_project 의 python).

    bash web/mission.sh                 시뮬레이션과 시험(시뮬레이터 속 로봇)만 시킬 수 있다
    bash web/mission.sh --real          실제 로봇에게도 시킬 수 있다 (로봇이 움직인다)
    bash web/mission.sh --port 8095 --new-key

켜면 터미널에 주소가 나온다. 내 PC 에서 그 포트를 서버로 잇고(ssh -N -L 8095:localhost:8095 ...) 브라우저로 연다.

하는 일
  - 심부름: 페이지에서 받은 말과 설정으로 exp/mission.py 를 --monitor 로 켜고, 그것이 내는 줄을 페이지로 이어 준다 (SSE).
    정지는 Ctrl+C 와 같은 신호(SIGINT)를 보낸다: mission.py 가 0 속도를 보내고 닫는다. 4초 안에 끝나지 않으면 더 센 신호를 보낸다.
    싣고 내리기와 출발 확인은 mission.py 가 Enter 를 기다리는 자리에 페이지의 확인 단추가 줄바꿈을 넣는다.
  - 준비: 언어 모델(llm/serve.sh), 시뮬레이터(sim/isaac/run_twin_view.sh), 로봇의 구동부(ssh robot ./bringup.sh)를 켜고 끈다. 실제 주행 전의 점검(exp/real_check.py)을 돌린다.
  - 기록: exp/out/live/mission_*.json 을 목록으로 보여 주고, 고르면 지나간 길과 일어난 일을 지도에 다시 그린다.
  - 트윈 화면: Isaac Sim 이 그리는 3D 장면을 페이지로 넘긴다 (/twin/frame.jpg. 시뮬레이터가 그림 없이 켜져 있으면 나오지 않는다).
    시뮬레이션과 시험에서는 로봇이 다니는 그 장면이다. 실제 로봇에서는 '비추기': 로봇이 추정한 자리와 트윈에 넣은 물체를 시뮬레이터에 보내,
    같은 장면 속의 로봇 모형이 실제 로봇을 따라가고 본 물체가 주황 상자로 선다 (시뮬레이터의 /api/exp/mirror). 시뮬레이터가 꺼져 있어도 실제 주행은 된다.

안전
  - 127.0.0.1 에서만 받는다. 공용 서버라 다른 사용자가 같은 포트로 들어올 수 있으므로, 주소에 붙은 열쇠(~/.config/labrunner/mission_web_key, 600)가 있어야 열린다.
  - 실제 로봇의 심부름은 --real 로 켰을 때만 시킬 수 있다. 출발하기 전에 로봇의 상태와 지도에서 찾은 자리를 보여 주고 확인을 한 번 받는다.
  - 실제 로봇이 움직이는 동안 페이지가 8초 넘게 연결되어 있지 않으면 세운다 (보는 사람 없이 다니지 않게).
  - 이 프로그램이 죽으면 mission.py 는 받는 쪽이 사라진 것을 알고 스스로 멈춘다. 그 아래에 노트북의 중계(0.5초)와 로봇의 감시 프로그램(0.6초)이 있다.
"""
import argparse
import collections
import hmac
import http.client
import json
import math
import os
import queue
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp"))
import executor  # noqa: E402
import mission as mission_mod  # noqa: E402
import world  # noqa: E402
from twin_live import LiveTwin  # noqa: E402

PY = sys.executable
LIVE = ROOT / "exp" / "out" / "live"
KEY_FILE = Path.home() / ".config" / "labrunner" / "mission_web_key"
SIM_PORT = 8091
MODELS = {"fast": "gemma4-31b-qat-fast-int8", "base": "gemma4-31b-qat"}      # 빠른 설정(3차 실험에서 고른 것) / 기본 설정
NUM = r"-?\d+(?:\.\d+)?"
RE_POSE = re.compile(rf"^{NUM},{NUM},{NUM}$")
RE_OBST = re.compile(rf"^(box|cart|barrier|person)@{NUM},{NUM}$")
WATCH_S = 8.0                    # 실제 로봇이 움직이는 동안 페이지가 이만큼 끊기면 세운다 (초)
WATCH_MODES = ("real", "test") if os.environ.get("LABRUNNER_WATCH_TEST") else ("real",)      # (시험용) 환경 변수를 주면 시뮬레이터 속 로봇에도 같은 감시를 건다
MIRROR_MODES = ("real",)         # 트윈 화면에 비추는 것은 실제 로봇뿐이다 (시뮬레이션과 시험에서는 시뮬레이터가 로봇의 몸이다)
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")


class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.seq = 0
        self.clients = set()
        self.allow_real = False
        self.key = ""
        self.port = 8095
        self.proc = None                 # 도는 mission.py
        self.mission = {"state": "idle", "args": None, "msgs": [], "trail": [], "tick": None, "ask": None, "started": None}
        self.jobs = {}                   # 이름 → {"running", "lines", "rc", "proc"}
        self.status = {"llm": {"up": False}, "sim": {"up": False}, "laptop": None, "robot": None, "gpus": []}
        self.alive = 0.0                 # 페이지가 마지막으로 살아 있다고 알린 때 (monotonic)
        self.history_cache = {}


S = State()


def publish(msg):
    """페이지들에 한 줄을 보낸다. 번호(seq)를 붙여, 처음 받은 모습(init)보다 앞선 것은 페이지가 버리게 한다."""
    with S.lock:
        S.seq += 1
        msg = dict(msg, seq=S.seq)
        data = ("data: " + json.dumps(msg, ensure_ascii=False, separators=(",", ":"), default=str) + "\n\n").encode()
        for q in list(S.clients):
            try:
                q.put_nowait(data)
            except queue.Full:
                S.clients.discard(q)
    return msg


# ── 지도 ──
def site_data():
    m = json.loads((ROOT / "twin" / "sites" / "corridor_1" / "model.json").read_text(encoding="utf-8"))
    tw = LiveTwin("corridor_1")
    places, edges = tw.geo
    shown = ("floor_corridor", "floor_room", "floor_unknown", "wall", "wall_assumed", "leaf", "panel", "object", "scanned")
    facing = dict(mission_mod.FACING)
    sx, sy, sdeg = (float(v) for v in mission_mod.START_POSE.split(","))
    starts = {p: ([sx, sy, sdeg] if p == "P1" else [round(xy[0], 2), round(xy[1], 2), facing.get(p, 0.0)]) for p, xy in places.items()}
    return {"name": m["name"], "title": m.get("title", m["name"]), "bounds": m["bounds"], "view_rotate_deg": m.get("view_rotate_deg", 0),
            "polys": [{"kind": p["kind"], "poly": p["poly"]} for p in m["prims"] if p["kind"] in shown and "poly" in p],
            "circles": [{"kind": p["kind"], "c": p["c"], "r": p["r"]} for p in m["prims"] if p["kind"] in shown and "r" in p],
            "spaces": m.get("spaces", []), "doors": [p for p in m.get("places", []) if p.get("kind") == "door"],
            "places": {k: [round(v[0], 3), round(v[1], 3)] for k, v in places.items()},
            "edges": [[[round(q[0], 3), round(q[1], 3)] for q in pts] for pts in edges.values()],
            "starts": starts, "lidar_x": world.LIDAR_X, "robot": {"front": 0.045, "rear": 0.105, "half_w": 0.089},
            "shapes": {k: list(v) for k, v in executor.OBSTACLE_SHAPES.items()},
            "limits": {"v": [0.05, 0.22], "w": [0.3, 1.2]}, "models": MODELS, "sim_port": SIM_PORT}


SITE = None


def twin_file(robot):
    return LIVE / ("twin_real.json" if robot == "real" else "twin.json")


def robot_at(robot):
    """지난 심부름이 끝난 자리 (mission.py 가 트윈 파일 옆에 적어 둔다). 없으면 None."""
    f = twin_file(robot)
    f = f.with_name(f.stem.replace("twin", "robot", 1) + ".json")
    try:
        d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        return d if d and d.get("pose") else None
    except (OSError, ValueError):
        return None


def twin_info(robot):
    path = twin_file(robot)
    if not path.exists():
        tw = LiveTwin("corridor_1")
        return {"file": path.name, "exists": False, "version": tw.version, "remembered": [], "snapshot": tw.snapshot(), "history": [], "saved": None, "robot_at": robot_at(robot)}
    d = json.loads(path.read_text(encoding="utf-8"))
    tw = LiveTwin.load(path)
    return {"file": path.name, "exists": True, "version": tw.version, "remembered": tw.remembered(), "snapshot": tw.snapshot(),
            "history": [{"version": h.get("version"), "text": h.get("text")} for h in tw.history[-8:]], "saved": d.get("saved"), "robot_at": robot_at(robot)}


# ── 트윈 화면 (Isaac Sim) ──
MIRROR = {"ev": threading.Event(), "pose": None, "things": None}


def sim_call(method, path, data=None, timeout=3.0):
    """시뮬레이터의 웹 주소를 부른다. (상태 번호, 머리말, 본문)"""
    c = http.client.HTTPConnection("127.0.0.1", SIM_PORT, timeout=timeout)
    try:
        body = json.dumps(data).encode() if data is not None else None
        c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()
    finally:
        c.close()


def things_for_mirror(snap):
    """트윈의 물체들을 시뮬레이터에 세울 상자로: 자리, 크기(길 방향 × 폭 방향), 길의 방향."""
    places = dict(SITE["places"], **(snap.get("places") or {}))
    out = []
    for oid, t in (snap.get("things") or {}).items():
        u, v = places.get(t["edge"][0]), places.get(t["edge"][1])
        yaw = math.degrees(math.atan2(v[1] - u[1], v[0] - u[0])) if u and v else 90.0
        out.append({"id": oid, "xy": [t["xy"][0], t["xy"][1]], "size": [t["depth"], t["width"]], "yaw_deg": round(yaw, 1)})
    for oid, o in (snap.get("sights") or {}).items():           # 길을 막지 않는 '본 물체'도 세운다 (크기는 지도의 x, y 방향)
        out.append({"id": oid, "xy": list(o["xy"]), "size": list(o["size"]), "yaw_deg": 0.0})
    return out


def mirror_note(msg):
    """실제 로봇의 심부름이 낸 줄에서 비출 것(로봇의 자리, 트윈의 물체)을 챙긴다."""
    t = msg.get("t")
    if t in ("tick", "robot") and msg.get("pose"):
        MIRROR["pose"] = msg["pose"]
    elif t in ("hello", "result") and msg.get("twin"):
        MIRROR["things"] = things_for_mirror(msg["twin"])
    elif t == "twin":
        MIRROR["things"] = things_for_mirror(msg)
    else:
        return
    MIRROR["ev"].set()


def mirror_worker():
    """(다른 스레드) 챙겨 둔 것을 시뮬레이터에 보낸다. 시뮬레이터가 꺼져 있거나 느려도 심부름에는 영향이 없다."""
    while True:
        MIRROR["ev"].wait()
        MIRROR["ev"].clear()
        if not S.status["sim"].get("up"):
            time.sleep(1.0)
            continue
        try:
            sim_call("POST", "/api/exp/mirror", {k: MIRROR[k] for k in ("pose", "things") if MIRROR[k] is not None}, timeout=1.0)
        except (OSError, http.client.HTTPException):
            time.sleep(0.5)
        time.sleep(0.05)


# ── 심부름 ──
def on_mission_msg(msg):
    with S.lock:
        ms = S.mission
        t = msg.get("t")
        if (ms["args"] or {}).get("robot") in MIRROR_MODES:
            mirror_note(msg)
        if t == "tick":
            x, y = msg["pose"][0], msg["pose"][1]
            tr = ms["trail"]
            if not tr or abs(tr[-1][0] - x) + abs(tr[-1][1] - y) > 0.03:
                tr.append([x, y])
            keep = ms["tick"] or {}
            ms["tick"] = dict(msg, ranges_cm=msg.get("ranges_cm") or keep.get("ranges_cm"), truth=msg.get("truth") or keep.get("truth"), link=msg.get("link") or keep.get("link"))
        else:
            if t == "ask":
                ms["ask"] = msg
            elif t in ("answered", "stopped", "result"):
                ms["ask"] = None
            if len(ms["msgs"]) < 4000:
                ms["msgs"].append(msg)
        publish(msg)


def mission_reader(proc):
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith("@@"):
            try:
                msg = json.loads(line[2:])
            except ValueError:
                continue
            on_mission_msg(msg)
        elif line.strip():
            on_mission_msg({"t": "text", "line": ANSI.sub("", line)})
    rc = proc.wait()
    with S.lock:
        S.mission["state"], S.mission["ask"] = "idle", None
        S.proc = None
    on_mission_msg({"t": "ended", "rc": rc})


def start_mission(d):
    say = " ".join(str(d.get("say", "")).split())
    robot = d.get("robot")
    if not say or len(say) > 200:
        return "시킬 말을 적어 주세요 (200자까지)."
    if say.startswith("-"):
        return "말은 '-' 로 시작할 수 없습니다."
    if robot not in ("sim", "test", "real"):
        return "대상이 잘못됐습니다."
    if robot == "real" and not S.allow_real:
        return "실제 로봇은 콘솔을 --real 로 켰을 때만 시킬 수 있습니다 (bash web/mission.sh --real)."
    start = d.get("start") or ""                                # 비어 있으면 지난 심부름이 끝난 자리에서 이어 간다 (mission.py 가 정한다)
    if start and start not in SITE["places"]:
        return f"모르는 지점입니다: {start}"
    pose = str(d.get("start_pose") or "").replace(" ", "")
    if pose and not RE_POSE.match(pose):
        return "놓은 자리는 x,y,방향(도) 로 적어 주세요. 예: 0.03,0.03,5"
    if pose and not start:
        return "놓은 자리를 적을 때는 시작하는 지점도 골라 주세요."
    try:
        vmax = min(0.22, max(0.05, float(d.get("vmax", 0.22))))
        wmax = min(1.2, max(0.3, float(d.get("wmax", 1.2))))
    except (TypeError, ValueError):
        return "속도가 잘못됐습니다."
    obst = str(d.get("obstacles") or "").split()
    if robot == "real":
        obst = []
    if len(obst) > 6 or any(not RE_OBST.match(o) for o in obst):
        return "물체는 이름@x,y 로 적어 주세요 (이름: box, cart, barrier, person). 예: cart@2.03,6.2"
    with S.lock:
        if S.proc is not None:
            return "심부름이 이미 돌고 있습니다."
        if any(j["running"] for n, j in S.jobs.items() if n == "check"):
            return "점검이 끝난 뒤에 시작하세요."
        llm = S.status["llm"]
        if not llm.get("up"):
            return "언어 모델이 꺼져 있습니다. 준비에서 먼저 켜세요."
        if robot in ("sim", "test") and not S.status["sim"].get("up"):
            return "시뮬레이터가 꺼져 있습니다. 준비에서 먼저 켜세요."
        fast = "fast" in (llm.get("model") or "")
        env = dict(os.environ, LABRUNNER_REPAIR_FORMAT="lean" if fast else "full", LABRUNNER_REPAIR_VIEW="compact" if fast else "std", PYTHONUNBUFFERED="1")
        cmd = [PY, "-u", str(ROOT / "exp" / "mission.py"), say, "--robot", robot, "--vmax", f"{vmax:.2f}", "--wmax", f"{wmax:.2f}", "--monitor",
               "--sim", f"http://127.0.0.1:{SIM_PORT}"]
        if start:
            cmd += ["--start", start]
        if pose:
            cmd += ["--start-pose", pose]
        if obst:
            cmd += ["--obstacles", " ".join(obst)]
        args = {"say": say, "robot": robot, "start": start, "start_pose": pose, "vmax": vmax, "wmax": wmax, "obstacles": " ".join(obst), "model": llm.get("model")}
        S.mission = {"state": "running", "args": args, "msgs": [], "trail": [], "tick": None, "ask": None, "started": time.time()}
        S.alive = time.monotonic()
        S.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  start_new_session=True)
        publish({"t": "started", "args": args})
        threading.Thread(target=mission_reader, args=(S.proc,), daemon=True).start()
    return None


def stop_mission(why="정지 단추"):
    with S.lock:
        proc = S.proc
        if proc is None:
            return False
        S.mission["state"] = "stopping"
    publish({"t": "text", "line": f"■ 멈춥니다: {why}"})
    publish({"t": "stop_reason", "why": why})

    def run():
        try:
            proc.send_signal(signal.SIGINT)                    # Ctrl+C 와 같다: mission.py 가 0 속도를 보내고 닫는다
            try:
                proc.wait(timeout=4)
                return
            except subprocess.TimeoutExpired:
                proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)            # 중계의 입력이 닫혀 0 속도가 나간다
        except (OSError, ProcessLookupError):
            pass
    threading.Thread(target=run, daemon=True).start()
    return True


def confirm_mission():
    with S.lock:
        if S.proc is None or S.mission["ask"] is None:
            return False
        try:
            S.proc.stdin.write("\n")
            S.proc.stdin.flush()
        except (OSError, ValueError):
            return False
    return True


def watch_page():
    """실제 로봇이 움직이는 동안 보는 페이지가 사라지면 세운다."""
    while True:
        time.sleep(1.0)
        with S.lock:
            real = S.proc is not None and S.mission["state"] == "running" and (S.mission["args"] or {}).get("robot") in WATCH_MODES
            gone = time.monotonic() - S.alive
        if real and gone > WATCH_S:
            stop_mission(f"보는 페이지가 {WATCH_S:.0f}초 넘게 연결되지 않았다")


# ── 준비: 켜고 끄는 것들 ──
def job_line(name, line):
    line = ANSI.sub("", line).rstrip()
    if not line:
        return
    with S.lock:
        S.jobs[name]["lines"].append(line)
    publish({"t": "job", "name": name, "line": line})


def run_steps(name, steps, env=None):
    """명령들을 차례로 돌리며 나오는 줄을 페이지로 보낸다 (하나가 실패하면 멈춘다)."""
    with S.lock:
        if S.jobs.get(name, {}).get("running"):
            return "이미 하고 있습니다."
        S.jobs[name] = {"running": True, "lines": collections.deque(maxlen=200), "rc": None, "proc": None}
    publish({"t": "job", "name": name, "running": True})

    def run():
        rc = 0
        for cmd in steps:
            try:
                p = subprocess.Popen(cmd, cwd=str(ROOT), env=dict(os.environ, PYTHONUNBUFFERED="1", **(env or {})), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            except OSError as e:
                job_line(name, f"켜지 못했습니다: {e}")
                rc = 1
                break
            with S.lock:
                S.jobs[name]["proc"] = p
            for line in p.stdout:
                job_line(name, line)
            rc = p.wait()
            if rc != 0:
                break
        with S.lock:
            S.jobs[name].update(running=False, rc=rc, proc=None)
        publish({"t": "job", "name": name, "running": False, "rc": rc})
        probe_local()
    threading.Thread(target=run, daemon=True).start()
    return None


def free_gpu_low():
    """비어 있는 GPU 가운데 번호가 가장 작은 것 (언어 모델은 큰 번호부터 잡는다: 서로 겹치지 않게)."""
    for g in gpus_now():
        if g["used"] < 1500:
            return g["index"]
    return None


def gpus_now():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8).stdout
        return [{"index": int(a), "used": int(b), "total": int(c)} for a, b, c in (x.split(",") for x in out.strip().splitlines())]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def do_service(d):
    what, act = d.get("what"), d.get("act")
    if what == "llm" and act == "start":
        key = d.get("model") if d.get("model") in MODELS else "fast"
        steps = [["bash", "llm/serve.sh", "start", MODELS[key]]]
        if key == "fast":                                       # suffix decoding 은 앞선 답을 보고 미리 쓴다: 켠 뒤에 한 번 데운다
            steps.append(["python3", "exp/warm_llm.py", "--format", "lean", "--view", "compact"])
        if S.status["llm"].get("up"):
            return "언어 모델이 이미 켜져 있습니다. 다른 설정으로 바꾸려면 먼저 끄세요."
        return run_steps("llm", steps)
    if what == "llm" and act == "stop":
        with S.lock:
            if S.proc is not None:
                return "심부름이 도는 동안에는 끌 수 없습니다."
        return run_steps("llm", [["bash", "llm/serve.sh", "stop"]])
    if what == "sim" and act == "start":
        if S.status["sim"].get("up"):
            return "시뮬레이터가 이미 켜져 있습니다."
        gpu = free_gpu_low()
        if gpu is None:
            return "비어 있는 GPU 가 없습니다 (nvidia-smi 로 확인하세요)."
        with S.lock:
            if S.jobs.get("sim", {}).get("running"):
                return "이미 켜는 중입니다."
            S.jobs["sim"] = {"running": True, "lines": collections.deque(maxlen=200), "rc": None, "proc": None}
        LIVE.mkdir(parents=True, exist_ok=True)
        log = open(LIVE / f"sim_{SIM_PORT}.log", "w")
        subprocess.Popen(["bash", "sim/isaac/run_twin_view.sh", "--site", "corridor_1", "--exp", "--port", str(SIM_PORT), "--width", "960", "--height", "540", "--quality", "80"], cwd=str(ROOT),
                         env=dict(os.environ, LABRUNNER_GPU=str(gpu)), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        job_line("sim", f"시뮬레이터를 켭니다 (GPU {gpu}). 1 ~ 2분 걸립니다. 기록: exp/out/live/sim_{SIM_PORT}.log")

        def wait_up():
            t0 = time.monotonic()
            while time.monotonic() - t0 < 300 and not S.status["sim"].get("up"):
                time.sleep(2.0)
            up = bool(S.status["sim"].get("up"))
            job_line("sim", "시뮬레이터가 준비됐습니다." if up else "5분이 지나도 켜지지 않았습니다. 기록을 확인하세요.")
            with S.lock:
                S.jobs["sim"].update(running=False, rc=0 if up else 1)
            publish({"t": "job", "name": "sim", "running": False, "rc": 0 if up else 1})
        threading.Thread(target=wait_up, daemon=True).start()
        publish({"t": "job", "name": "sim", "running": True})
        return None
    if what == "sim" and act == "stop":
        with S.lock:
            if S.proc is not None and (S.mission["args"] or {}).get("robot") in ("sim", "test"):
                return "심부름이 도는 동안에는 끌 수 없습니다."
        return run_steps("sim", [["bash", "sim/isaac/run_twin_view.sh", "--stop", "--port", str(SIM_PORT)]])
    if what == "bringup" and act == "start":
        with S.lock:
            if S.jobs.get("bringup", {}).get("running"):
                return "이미 켜져 있습니다."
            S.jobs["bringup"] = {"running": True, "lines": collections.deque(maxlen=200), "rc": None, "proc": None}
            try:
                p = subprocess.Popen(["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "robot", "./bringup.sh"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                S.jobs["bringup"]["running"] = False
                return f"켜지 못했습니다: {e}"
            S.jobs["bringup"]["proc"] = p
        publish({"t": "job", "name": "bringup", "running": True})

        def read():
            for raw in p.stdout:
                job_line("bringup", raw.decode(errors="replace"))
            rc = p.wait()
            with S.lock:
                S.jobs["bringup"].update(running=False, rc=rc, proc=None)
            publish({"t": "job", "name": "bringup", "running": False, "rc": rc})
            probe_remote(force=True)
        threading.Thread(target=read, daemon=True).start()
        return None
    if what == "bringup" and act == "stop":
        with S.lock:
            if S.proc is not None and (S.mission["args"] or {}).get("robot") == "real":
                return "심부름이 도는 동안에는 끌 수 없습니다. 먼저 정지하세요."
            p = S.jobs.get("bringup", {}).get("proc")
        if p is None:
            return "이 페이지에서 켠 구동부가 없습니다 (터미널에서 켰으면 그 터미널에서 Ctrl+C)."
        stop_bringup(p)
        return None
    if what == "check":
        with S.lock:
            if S.proc is not None:
                return "심부름이 도는 동안에는 점검할 수 없습니다 (같은 중계를 쓴다)."
        pose = str(d.get("start_pose") or "").replace(" ", "")
        if pose and not RE_POSE.match(pose):
            return "놓은 자리는 x,y,방향(도) 로 적어 주세요."
        start, at = d.get("start") or "", robot_at("real")
        if not pose and not start and at:                       # 지난 심부름이 끝난 자리에서
            pose = f"{at['pose'][0]:.3f},{at['pose'][1]:.3f},{math.degrees(at['pose'][2]):.1f}"
        if not pose and (start or "P1") in SITE["starts"]:
            pose = ",".join(str(v) for v in SITE["starts"][start or "P1"])
        fast = "fast" in (S.status["llm"].get("model") or "")
        return run_steps("check", [[PY, "-u", "exp/real_check.py", "--start-pose", pose or mission_mod.START_POSE]],
                         env={"LABRUNNER_REPAIR_FORMAT": "lean" if fast else "full", "LABRUNNER_REPAIR_VIEW": "compact" if fast else "std"})
    return "모르는 요청입니다."


def stop_bringup(p):
    def run():
        try:
            p.stdin.write(b"\x03")                             # 그 터미널에서 Ctrl+C 를 누른 것과 같다
            p.stdin.flush()
            p.wait(timeout=8)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                p.terminate()
            except OSError:
                pass
    threading.Thread(target=run, daemon=True).start()


# ── 상태 살피기 ──
def http_ok(port, path, timeout=1.5):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", path)
        r = c.getresponse()
        r.read()
        c.close()
        return r.status == 200
    except (OSError, http.client.HTTPException):
        return False


def sim_ready():
    """시뮬레이터의 상태: 켜져서 라이다를 내고 있는가 (웹 주소는 장면을 다 읽기 전에 먼저 열린다), 그림을 만드는가, 보기 방식, 비추는 중인가."""
    try:
        d = json.loads(sim_call("GET", "/api/exp/obs", timeout=1.5)[2])
        if not (d.get("scan") or {}).get("ranges"):
            return {"up": False}
        st = json.loads(sim_call("GET", "/api/state", timeout=1.5)[2])
        return {"up": True, "video": (st.get("jpeg_kb") or 0) > 0, "view": st.get("view"), "mirror": bool(d.get("mirror"))}
    except (OSError, http.client.HTTPException, ValueError):
        return {"up": False}


def probe_local():
    llm = {"up": False}
    try:
        st = json.loads((ROOT / "llm" / "out" / "server.json").read_text())
        if st.get("port"):
            llm = {"up": http_ok(st["port"], "/health"), "model": st.get("model"), "port": st["port"], "gpus": st.get("gpus")}
    except (OSError, ValueError):
        pass
    sim = sim_ready()
    with S.lock:
        llm["starting"] = bool(S.jobs.get("llm", {}).get("running"))
        sim["starting"] = bool(S.jobs.get("sim", {}).get("running"))
        new = dict(S.status, llm=llm, sim=sim, gpus=gpus_now())
        changed = new != S.status
        S.status = new
    if changed:
        publish({"t": "status", "status": new})


LAST_REMOTE = [0.0]


def probe_remote(force=False):
    """노트북까지 가는 길과 로봇의 구동부. SSH 를 쓰므로 가끔만 본다 (실제 심부름이나 점검이 도는 동안에는 보지 않는다)."""
    with S.lock:
        busy = (S.proc is not None and (S.mission["args"] or {}).get("robot") == "real") or S.jobs.get("check", {}).get("running")
    if busy and not force:
        return
    LAST_REMOTE[0] = time.monotonic()
    opt = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]
    laptop = robot = None
    try:
        laptop = subprocess.run(["ssh"] + opt + ["laptop", "true"], capture_output=True, timeout=12).returncode == 0
        if laptop:
            r = subprocess.run(["ssh"] + opt + ["robot", "pgrep -f '[t]urtlebot3_ros' > /dev/null && echo on || echo off"], capture_output=True, text=True, timeout=20)
            robot = {"reach": r.returncode == 0, "bringup": r.stdout.strip() == "on"}
        else:
            robot = {"reach": False, "bringup": False}
    except (OSError, subprocess.SubprocessError):
        laptop = bool(laptop)
        robot = robot or {"reach": False, "bringup": False}
    with S.lock:
        new = dict(S.status, laptop=laptop, robot=robot)
        changed = new != S.status
        S.status = new
    if changed:
        publish({"t": "status", "status": new})


def prober():
    while True:
        try:
            probe_local()
            with S.lock:
                seen = time.monotonic() - S.alive < 20
            if seen and time.monotonic() - LAST_REMOTE[0] > 20:
                probe_remote()
        except Exception as e:                                 # 살피다 난 잘못으로 콘솔이 죽지 않게 한다
            print(f"[probe] {type(e).__name__}: {e}", flush=True)
        time.sleep(4.0)


# ── 기록 ──
def history_list():
    out = []
    for f in sorted(LIVE.glob("mission_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:60]:
        key = (f.name, f.stat().st_mtime)
        if key not in S.history_cache:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                S.history_cache[key] = {"name": f.name, "when": d.get("when"), "command": d.get("command"), "robot": d.get("robot"), "outcome": d.get("outcome"),
                                        "outcome_text": mission_mod.OUTCOME.get(d.get("outcome"), d.get("outcome")), "seconds": d.get("sim_seconds")}
            except (OSError, ValueError):
                continue
        out.append(S.history_cache[key])
    return out


def history_one(name):
    if not re.match(r"^mission_[a-z]+_\d{4}_\d{6}\.json$", name):
        return None
    f = LIVE / name
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    events = []
    for e in d.get("events", []):
        text, big = mission_mod.event_text(e, d.get("llm", []))
        events.append({"sim_time": e.get("sim_time"), "kind": e["kind"], "text": text, "big": big})
    snaps = (d.get("twin") or {}).get("snapshots") or []
    return {"name": name, "when": d.get("when"), "command": d.get("command"), "robot": d.get("robot"), "outcome": d.get("outcome"),
            "outcome_text": mission_mod.OUTCOME.get(d.get("outcome"), d.get("outcome")), "why": d.get("blocked_reason"), "seconds": d.get("sim_seconds"),
            "final_place": d.get("final_place"), "trail": [[p[1], p[2]] for p in d.get("traj", [])], "final_pose": d.get("final_pose"), "events": events,
            "llm": [{"kind": c["kind"], "seconds": c["seconds"], "model": c.get("model")} for c in d.get("llm", [])],
            "twin": snaps[-1] if snaps else None, "twin_notes": [h.get("text") for h in (d.get("twin") or {}).get("history", [])],
            "localization": {k: v for k, v in (d.get("localization") or {}).items() if k != "poses"} or None, "repairs": d.get("repairs"), "safety_stops": d.get("safety_stops")}


# ── 웹 ──
LOCAL = ("localhost", "127.0.0.1", "[::1]")


def host_of(value):
    value = (value or "").strip()
    if "//" in value:
        value = urlparse(value).netloc
    return value.rsplit(":", 1)[0] if value.count(":") == 1 or value.startswith("[") else value


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LabRunnerMission"

    def log_message(self, *_a):
        pass

    def _send(self, code, body=b"", ctype="application/json; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str).encode())

    def _authed(self):
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "lr_mission" and hmac.compare_digest(v, S.key):
                return True
        return False

    def _guard(self, post=False):
        """이 서버의 주소로 온 요청인가, 열쇠가 있는가."""
        if host_of(self.headers.get("Host")) not in LOCAL:
            self._send(403, "이 주소로는 열 수 없습니다.".encode(), "text/plain; charset=utf-8")
            return False
        origin = self.headers.get("Origin")
        if post and origin and host_of(origin) not in LOCAL:
            self._send(403, b"", "text/plain")
            return False
        if not self._authed():
            self._send(403, "열쇠가 없습니다. 콘솔을 켠 터미널에 나온 주소(…/?k=…)로 여세요.".encode(), "text/plain; charset=utf-8")
            return False
        return True

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/" and "k" in parse_qs(u.query):
            if host_of(self.headers.get("Host")) in LOCAL and hmac.compare_digest(parse_qs(u.query)["k"][0], S.key):
                hold = parse_qs(u.query).get("hold", [""])[0]
                self._send(302, b"", extra={"Location": "/" + (f"?hold={int(hold)}" if hold.isdigit() else ""),
                                            "Set-Cookie": f"lr_mission={S.key}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000"})
            else:
                self._send(403, "열쇠가 맞지 않습니다.".encode(), "text/plain; charset=utf-8")
            return
        if not self._guard():
            return
        if u.path == "/":
            body = (HERE / "static" / "mission.html").read_bytes()
            hold = parse_qs(u.query).get("hold", [""])[0]
            if hold.isdigit():                                  # 화면을 찍어 볼 때: 다 그려질 때까지 '다 읽음' 을 늦춘다 (시험용)
                body = body.replace(b"</body>", b'<img src="/api/hold?ms=%d" hidden></body>' % min(int(hold), 20000))
            self._send(200, body, "text/html; charset=utf-8")
        elif u.path == "/api/hold":
            ms = parse_qs(u.query).get("ms", ["0"])[0]
            time.sleep(min(int(ms), 20000) / 1000 if ms.isdigit() else 0)
            self._send(200, b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;", "image/gif")
        elif u.path == "/api/site":
            self._json(SITE)
        elif u.path == "/api/twin":
            robot = parse_qs(u.query).get("robot", ["sim"])[0]
            self._json(twin_info("real" if robot == "real" else "sim"))
        elif u.path == "/api/history":
            self._json(history_list())
        elif u.path.startswith("/api/history/"):
            d = history_one(u.path.rsplit("/", 1)[1])
            self._json(d or {"error": "없는 기록입니다"}, 200 if d else 404)
        elif u.path == "/api/stream":
            self._stream()
        elif u.path == "/twin/frame.jpg":                       # 시뮬레이터가 그린 그림 한 장 (after 보다 새 것이 나올 때까지 기다린다)
            after = parse_qs(u.query).get("after", ["0"])[0]
            try:
                code, head, body = sim_call("GET", f"/frame.jpg?after={int(after) if after.isdigit() else 0}", timeout=4.0)
            except (OSError, http.client.HTTPException):
                code, head, body = 503, {}, b""
            if code == 200:
                self._send(200, body, "image/jpeg", {"X-Frame": head.get("X-Frame", "0")})
            else:
                self._send(204 if code == 204 else 503, b"", "text/plain")
        else:
            self._send(404, b"", "text/plain")

    def _stream(self):
        q = queue.Queue(maxsize=4000)
        with S.lock:
            ms = S.mission
            init = {"t": "init", "seq": S.seq, "allow_real": S.allow_real, "status": S.status, "watch_s": WATCH_S,
                    "jobs": {n: {"running": j["running"], "rc": j["rc"], "lines": list(j["lines"])[-40:]} for n, j in S.jobs.items()},
                    "mission": {"state": ms["state"], "args": ms["args"], "msgs": list(ms["msgs"]), "trail": list(ms["trail"]), "tick": ms["tick"], "ask": ms["ask"]}}
            S.clients.add(q)
            S.alive = time.monotonic()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(("data: " + json.dumps(init, ensure_ascii=False, separators=(",", ":"), default=str) + "\n\n").encode())
            self.wfile.flush()
            while q in S.clients:
                try:
                    data = q.get(timeout=5.0)
                except queue.Empty:
                    data = b": keep\n\n"
                self.wfile.write(data)
                self.wfile.flush()
        except (OSError, ValueError):
            pass
        finally:
            with S.lock:
                S.clients.discard(q)
            self.close_connection = True

    def do_POST(self):
        if not self._guard(post=True):
            return
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            d = json.loads(self.rfile.read(n) or b"{}") if 0 < n < 20000 else {}
        except (ValueError, OSError):
            d = {}
        if u.path == "/api/alive":
            S.alive = time.monotonic()
            self._json({"ok": True})
        elif u.path == "/api/start":
            err = start_mission(d)
            self._json({"ok": err is None, "error": err})
        elif u.path == "/api/stop":
            self._json({"ok": stop_mission()})
        elif u.path == "/api/confirm":
            self._json({"ok": confirm_mission()})
        elif u.path == "/api/service":
            err = do_service(d)
            self._json({"ok": err is None, "error": err})
        elif u.path == "/twin/view":                            # 트윈 화면의 보기 방식
            try:
                code, _h, body = sim_call("POST", "/api/view", {"view": str(d.get("view"))[:20]})
                self._json({"ok": code == 200})
                threading.Thread(target=probe_local, daemon=True).start()
            except (OSError, http.client.HTTPException):
                self._json({"ok": False, "error": "시뮬레이터에 닿지 않습니다"})
        elif u.path == "/twin/show":                            # 쉬는 동안: 실제 로봇의 트윈에 남아 있는 물체를 트윈 화면에 세워 둔다
            with S.lock:
                idle = S.proc is None
            if idle and d.get("robot") == "real" and S.status["sim"].get("up"):
                MIRROR["things"] = things_for_mirror(twin_info("real")["snapshot"])
                MIRROR["ev"].set()
            self._json({"ok": True})
        elif u.path == "/api/forget":
            robot = "real" if d.get("robot") == "real" else "sim"
            with S.lock:
                busy = S.proc is not None
            if busy:
                self._json({"ok": False, "error": "심부름이 도는 동안에는 되돌릴 수 없습니다."})
                return
            r = subprocess.run([PY, str(ROOT / "exp" / "mission.py"), "--forget", "--robot", robot], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
            publish({"t": "twin_reset", "robot": robot})
            self._json({"ok": r.returncode == 0, "error": None if r.returncode == 0 else (r.stdout + r.stderr)[-300:]})
        else:
            self._send(404, b"", "text/plain")


def main():
    global SITE, SIM_PORT
    ap = argparse.ArgumentParser(description="심부름 콘솔 (명령과 지켜보기)")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--sim-port", type=int, default=8091, help="시뮬레이터의 포트 (다른 포트에 켜 둔 것을 쓸 때)")
    ap.add_argument("--real", action="store_true", help="실제 로봇의 심부름도 시킬 수 있게 한다 (로봇이 움직인다)")
    ap.add_argument("--new-key", action="store_true", help="주소에 붙는 열쇠를 새로 만든다 (전에 연 페이지는 다시 열어야 한다)")
    ap.add_argument("--key-file", default="", help="(시험용) 열쇠를 둘 다른 파일. 시험하는 콘솔이 쓰는 열쇠와 실제로 쓰는 열쇠를 나눈다")
    a = ap.parse_args()
    global KEY_FILE
    if a.key_file:
        KEY_FILE = Path(a.key_file)
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    if a.new_key or not KEY_FILE.exists() or len(KEY_FILE.read_text().strip()) < 16:
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(18))
    os.chmod(KEY_FILE, 0o600)
    S.key, S.allow_real, S.port = KEY_FILE.read_text().strip(), a.real, a.port
    SIM_PORT = a.sim_port
    SITE = site_data()
    LIVE.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=prober, daemon=True).start()
    threading.Thread(target=watch_page, daemon=True).start()
    threading.Thread(target=mirror_worker, daemon=True).start()
    print(f"심부름 콘솔을 켰습니다 ({'실제 로봇도 시킬 수 있음' if a.real else '시뮬레이션과 시험만. 실제 로봇은 --real'}).\n"
          f"  내 PC 에서:  ssh -N -L {a.port}:localhost:{a.port} user@server\n"
          f"  브라우저로:  http://localhost:{a.port}/?k={S.key}\n"
          f"끝낼 때는 Ctrl+C (도는 심부름과 이 페이지에서 켠 구동부를 멈춘다. 언어 모델과 시뮬레이터는 켜 둔 채로 남는다).", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("\n닫습니다.", flush=True)
        with S.lock:
            proc, bp = S.proc, S.jobs.get("bringup", {}).get("proc")
        if proc is not None:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=6)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
        if bp is not None:
            try:
                bp.stdin.write(b"\x03")
                bp.stdin.flush()
                bp.wait(timeout=8)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                bp.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
