#!/usr/bin/env python3
"""실제 로봇과 주고받기 (서버에서 실행). 실행기(exp/executor.py)에는 시뮬레이터(executor.Sim)와 통신(link.Link)처럼 보인다.

    robot = RealRobot(smap, start_pose=(0.03, 0.03, 0.08))
    robot.open()                 노트북의 중계(exp/laptop_drive.py)를 켜고, 라이다가 들어오면 지도에서 자리를 찾는다
    Mission(robot, robot, ...)   실행기에 시뮬레이터 자리와 통신 자리에 함께 넣는다
    robot.close()                0 속도를 보내고 닫는다

길:  서버(실행기) ─SSH─ 노트북(laptop_drive.py) ─ROS 2, Wi-Fi─ 로봇(bringup: /scan, /odom 을 내고 /cmd_vel 을 받는다)
  - 라이다 한 바퀴(초당 10번)와 바퀴 기록이 노트북을 거쳐 올라온다. 여기서 한 바퀴 도는 동안의 움직임을 펴고(deskew) 지도 위의 자리를 추정한다 (exp/localize.py).
    시뮬레이터가 주던 것과 같은 모양으로 실행기에 준다: {"scan": {"seq", "sim_time", "pose", "ranges"}, "touches": [], "obstacles": {}}.
  - 속도 명령은 실행기가 초당 10번 send(v, w) 로 낸다. 노트북의 중계가 /cmd_vel 로 보낸다.
스스로 세우는 때 (alive 가 거짓이 되고, 실행기는 그 자리에서 끝낸다. 그 뒤로는 0 속도만 보낸다)
  - 라이다가 0.6초 넘게 오지 않는다 (Wi-Fi 끊김, 구동부 꺼짐)
  - 자리를 잃었다 (1.5초 동안 라이다 점이 지도의 벽에 붙지 않는다)
  - 중계가 끝났다
이것과 따로, 노트북의 중계는 명령이 0.5초 끊기면, 로봇의 감시 프로그램은 0.6초 끊기면 0 속도를 낸다.
"""
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import localize  # noqa: E402

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"]
STALE = 0.6                  # 라이다가 이만큼 오지 않으면 세운다 (초)


def start_candidates(pose, turns=(180.0, 90.0, -90.0)):
    """처음 자리의 후보들: 알려 준 자리, 그리고 같은 자리에서 방향만 돌린 것들 (로봇이 어느 쪽을 보고 있는지 확실하지 않을 때)."""
    return [tuple(float(v) for v in pose)] + [(float(pose[0]), float(pose[1]), localize.wrap(float(pose[2]) + math.radians(t))) for t in turns]


class RealRobot:
    def __init__(self, smap, start_pose, host="laptop", cmd_topic="/cmd_vel", relay_cmd=None, log=None, v_max=0.22, w_max=1.2, deskew=True, candidates=None):
        """relay_cmd 를 주면 SSH 대신 그 명령으로 중계를 켠다 (시험용: 서버 안에서 가짜 로봇과 잇는다).
        candidates 를 주면 처음 자리를 그 후보들 가운데 라이다에 가장 잘 맞는 것으로 잡는다 (start_tries 에 해 본 것이 남는다)."""
        self.candidates, self.start_tries, self.start_pick = [tuple(c) for c in candidates] if candidates else None, [], 0
        self.smap, self.host, self.cmd_topic, self.relay_cmd = smap, host, cmd_topic, relay_cmd
        self.v_max, self.w_max, self.use_deskew = v_max, w_max, deskew
        self.log = log or (lambda m: print(f"[robot] {m}", flush=True))
        self.loc = localize.Localizer(smap, start_pose)
        self.lock = threading.Lock()
        self.relay = None
        self.alive, self.why = False, ""
        self.seq = 0                 # 받은 라이다의 번호
        self.scan = None             # 실행기에 줄 것
        self.scan_at = 0.0           # 그것을 받은 때 (monotonic)
        self.status = {}
        self.poses = []              # 추정한 자리의 기록 (t, x, y, yaw, 벽에 붙은 점의 비율)
        self.cmd_seq, self.pending = 0, {}
        self.rtt, self.arrive = [], []
        self.sent = self.back = 0

    # ── 켜고 끄기 ──
    def open(self, wait=40.0):
        if self.relay_cmd:
            cmd = self.relay_cmd
        else:
            with open(HERE / "laptop_drive.py", "rb") as f:        # 켤 때마다 지금 파일을 넣어, 양쪽이 같은 판을 쓰게 한다
                r = subprocess.run(SSH + [self.host, "mkdir -p ~/labrunner/exp && cat > ~/labrunner/exp/laptop_drive.py"], stdin=f, capture_output=True, timeout=40)
            if r.returncode != 0:
                raise RuntimeError(f"{self.host} 에 중계 프로그램을 넣지 못했습니다: {r.stderr.decode(errors='replace').strip()[:200]}")
            subprocess.run(SSH + [self.host, "pkill -f '[l]aptop_drive.py'; true"], capture_output=True, timeout=30)
            real = "LR_REAL=1 " if self.cmd_topic == "/cmd_vel" else ""
            cmd = SSH + [self.host, "source /opt/ros/jazzy/setup.bash && source ~/robot_env.sh > /dev/null 2>&1 && "
                                    f"{real}LR_CMD_TOPIC={self.cmd_topic} LR_MAX_V={self.v_max} exec python3 -u ~/labrunner/exp/laptop_drive.py"]
        (HERE / "out" / "live").mkdir(parents=True, exist_ok=True)
        self.err_path = HERE / "out" / "live" / "relay_err.log"            # 중계가 낸 오류 (켜지지 않을 때 까닭을 보려는 것)
        self.err_log = open(self.err_path, "w")
        self.relay = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err_log, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            if self.relay.poll() is not None:
                break
            if self.seq >= 5:
                self.alive = True
                q = self.loc.quality
                self.log(f"로봇의 라이다가 들어옵니다. 지도에서 찾은 자리 ({self.loc.pose[0]:.2f}, {self.loc.pose[1]:.2f}), 방향 {math.degrees(self.loc.pose[2]):.0f}도. "
                         f"벽에 붙은 점 {100 * q['inliers']:.0f}%")
                return
            time.sleep(0.1)
        self.close()
        try:
            tail = " / 중계의 오류: " + " ".join(self.err_path.read_text(errors="replace").strip().splitlines()[-2:])[:300]
        except OSError:
            tail = ""
        raise RuntimeError("로봇의 라이다가 들어오지 않습니다 (노트북의 SSH 터널, 로봇 전원과 구동부(~/bringup.sh), Wi-Fi 를 확인하세요)" + tail)

    def close(self):
        self.alive = False
        if self.relay is not None:
            try:
                for _ in range(3):
                    self._write(0.0, 0.0)
                    time.sleep(0.05)
                self.relay.stdin.close()                           # 중계는 입력이 닫히면 0 속도를 세 번 보내고 끝난다
                self.relay.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.relay.kill()
            self.relay = None

    # ── 로봇에서 오는 것 ──
    def _read(self):
        relay = self.relay
        for line in relay.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            k = d.get("type")
            if k == "scan":
                self._on_scan(d)
            elif k == "ack":
                t = self.pending.pop(d.get("seq"), None)
                now = time.monotonic()
                with self.lock:
                    self.back += 1
                    self.arrive.append(now)
                    if t is not None:
                        self.rtt.append(now - t)
            elif k == "status":
                self.status = d
        if self.alive:
            self._stop("노트북의 중계가 끝났다")

    def _on_scan(self, d):
        od = d["odom"]
        r = localize.deskew(d["r"], od[3], od[4], d.get("scan_s") or 0.0) if self.use_deskew and (d.get("scan_s") or 0) > 0 else [float(v) for v in d["r"]]
        if self.seq == 0:
            if self.candidates:                                     # 처음 한 번은 넓게 찾는다: 후보가 여럿이면 가장 잘 맞는 것을 고른다
                tries, self.start_pick = self.loc.locate_best(r, self.candidates)
                self.start_tries = [{"told": t["told"], "pose": [round(float(v), 3) for v in t["pose"]], "inliers": t["inliers"]} for t in tries]
            else:
                self.loc.locate(r)
            self.loc.odom = [od[0], od[1], od[2]]
        else:
            self.loc.update(r, od[:3])
        pose = [float(v) for v in self.loc.pose]
        q = self.loc.quality
        with self.lock:
            self.seq += 1
            self.scan = {"seq": self.seq, "sim_time": float(d["t"]), "pose": pose, "ranges": [float(v) for v in r], "loc": dict(q), "odom": od}
            self.scan_at = time.monotonic()
            self.poses.append([round(float(d["t"]), 2), round(pose[0], 3), round(pose[1], 3), round(pose[2], 4), q["inliers"]])
        if q["lost"] and self.alive:
            self._stop("지도에서 자리를 잃었다 (라이다 점이 벽에 붙지 않는다)")

    def _stop(self, why):
        self.alive, self.why = False, why
        self.log(f"세웁니다: {why}")
        try:
            self._write(0.0, 0.0)
        except (OSError, ValueError):
            pass

    # ── 실행기가 시뮬레이터에 하던 것 ──
    def obs(self):
        with self.lock:
            return {"scan": dict(self.scan) if self.scan else None, "touches": [], "obstacles": {}, "rtf": 1.0, "setup": 0}

    def cmd(self, v, w):                                           # (시뮬레이터에는 통신이 돌아와서 넣던 것. 여기서는 쓰지 않는다)
        pass

    def setup(self, *_a, **_k):
        raise RuntimeError("실제 로봇은 옮겨 놓을 수 없습니다")

    def change(self, *_a, **_k):
        raise RuntimeError("실제 환경의 물체는 프로그램이 바꿀 수 없습니다")

    def record(self, *_a, **_k):
        return None

    # ── 실행기가 통신에 하던 것 ──
    def _write(self, v, w):
        self.cmd_seq += 1
        if len(self.pending) > 200:
            self.pending.clear()
        self.pending[self.cmd_seq] = time.monotonic()
        self.relay.stdin.write(json.dumps({"seq": self.cmd_seq, "v": round(v, 4), "w": round(w, 4)}) + "\n")
        self.relay.stdin.flush()

    def send(self, v, w):
        if self.alive and time.monotonic() - self.scan_at > STALE:
            self._stop(f"라이다가 {STALE}초 넘게 오지 않는다")
        if not self.alive:
            v = w = 0.0
        v = max(-self.v_max, min(self.v_max, float(v)))
        w = max(-self.w_max, min(self.w_max, float(w)))
        with self.lock:
            self.sent += 1
        try:
            self._write(v, w)
        except (OSError, ValueError, AttributeError):
            if self.alive:
                self._stop("중계에 쓸 수 없다")

    def stats(self, reset=False):
        with self.lock:
            r = sorted(self.rtt)
            out = {"mode": "real", "qos": None, "sent": self.sent, "back": self.back, "lost": max(0, self.sent - self.back), "watchdog_stops": self.status.get("relay_stops", 0)}
            if r:
                out["rtt_ms"] = {"median": round(statistics.median(r) * 1000, 1), "mean": round(statistics.fmean(r) * 1000, 1),
                                 "p95": round(r[min(len(r) - 1, int(len(r) * 0.95))] * 1000, 1), "max": round(r[-1] * 1000, 1)}
            else:
                out["rtt_ms"] = None
            gaps = [b - a for a, b in zip(self.arrive, self.arrive[1:]) if b - a > 0.3]
            out["stalls"] = {"count": len(gaps), "longest_s": round(max(gaps), 2) if gaps else 0.0}
            out["robot"] = dict(self.status)
            out["stopped_because"] = self.why
            if reset:
                self.rtt, self.arrive, self.sent, self.back = [], [], 0, 0
        return out
