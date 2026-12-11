#!/usr/bin/env python3
"""속도 명령이 로봇까지 갔다가 돌아오는 길 (시뮬레이션 실험용, 서버에서 실행).

    link = Link("robot", on_cmd=시뮬레이터에_넣는_함수)
    link.open()            노트북의 중계와 로봇의 그림자 명령 받이를 켠다
    link.send(v, w)        명령을 보낸다. 로봇이 돌려보내면 on_cmd(v, w) 가 불린다
    link.stats()           보낸 수, 돌아온 수, 잃은 수, 왕복 시간
    link.close()

"robot": 서버 → (SSH 터널) → 노트북 → (ROS 2, Wi-Fi) → 로봇 → 같은 길로 되돌아옴. 실제 주행에서 명령이 지나는 길과 같다.
         ROS 2 구간의 전달 방식은 qos 로 고른다: "reliable"(기본, 실제 /cmd_vel 과 같은 방식) 또는 "best_effort"(최신 것만).
         로봇에서는 robot/shadow_cmd.py 가 받아서 돌려보내기만 한다. /cmd_vel 로는 아무것도 가지 않으므로 바퀴는 움직이지 않는다.
         시뮬레이션 속 로봇은 돌아온 명령으로 움직인다: 통신이 늦으면 늦게 움직이고, 끊기면 선다.
"local": 통신 없이 바로 on_cmd 를 부른다 (개발할 때).
"emu":   노트북과 로봇 없이 통신을 흉내 낸다. 명령마다 1차 실험에서 잰 분포(exp/link_model.json)에서
         왕복 시간을 뽑아 그만큼 늦게 on_cmd 를 부른다. 가끔 오는 끊김(0.3 ~ 1초)과 잃는 명령, 로봇 쪽 감시(0.6초 동안 명령이 없으면
         0 속도)도 흉내 낸다. 노트북이나 로봇에는 아무것도 보내지 않는다. seed 가 같으면 같은 순서로 뽑힌다.

직접 실행하면 길을 재 본다 (로봇은 움직이지 않는다):  python3 exp/link.py [--seconds 20]
"""
import argparse
import heapq
import json
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"]
LOST_AFTER = 1.0             # 이 시간 안에 돌아오지 않은 명령은 잃은 것으로 센다 (초)


class Link:
    def __init__(self, mode, on_cmd, log=None, qos="reliable", seed=0):
        if mode not in ("robot", "local", "emu") or qos not in ("best_effort", "reliable"):
            raise ValueError((mode, qos))
        self.mode, self.on_cmd, self.qos = mode, on_cmd, qos
        self.rng = random.Random(seed)
        self.model = None            # emu: 잰 분포 (exp/link_model.json)
        self.heap, self.cond = [], threading.Condition()
        self.hold_until = self.last_due = 0.0
        self.next_spike = None
        self.log = log or (lambda m: print(f"[link] {m}", flush=True))
        self.lock = threading.Lock()
        self.seq = 0
        self.pending = {}            # seq → 보낸 시각
        self.rtt = []                # 왕복 시간 (초): 서버 → 노트북 → 로봇 → 노트북 → 서버
        self.hop = []                # 그 가운데 노트북 ↔ 로봇 구간 (초)
        self.arrive = []             # 돌아온 시각 (멈춤을 세는 데 쓴다)
        self.sent = self.back = self.lost = self.trips = 0
        self.status = {}
        self.robot_seen = False
        self.relay = self.shadow = None
        self.alive = False

    # ── 켜고 끄기 ──
    def _put(self, host, src, dst):
        """파일 하나를 보낸다 (실험을 켤 때마다 지금 파일을 넣어, 양쪽이 같은 판을 쓰게 한다)."""
        with open(src, "rb") as f:
            r = subprocess.run(SSH + [host, f"mkdir -p $(dirname {dst}) && cat > {dst}"], stdin=f, capture_output=True, timeout=40)
        if r.returncode != 0:
            raise RuntimeError(f"{host} 에 파일을 넣지 못했습니다: {r.stderr.decode(errors='replace').strip()[:200]}")

    def open(self, wait=40.0):
        """길을 연다. 명령이 한 번 돌아올 때까지 기다린다. 안 되면 RuntimeError."""
        if self.mode == "local":
            self.alive = True
            return
        if self.mode == "emu":
            self.model = json.loads((HERE / "link_model.json").read_text(encoding="utf-8"))
            self.alive = True
            threading.Thread(target=self._emulate, daemon=True).start()
            b = self.model["base"]
            self.log(f"통신을 흉내 냅니다 (왕복 {b['shift_ms']:g} ms + LogNormal({b['mu']}, {b['sigma']}), "
                     f"끊김 {1 / self.model['spike']['per_second']:.0f}초에 한 번). 노트북과 로봇에는 아무것도 보내지 않습니다.")
            return
        self._put("robot", ROOT / "robot" / "shadow_cmd.py", "~/labrunner/robot/shadow_cmd.py")
        self._put("laptop", HERE / "laptop_relay.py", "~/labrunner/exp/laptop_relay.py")
        subprocess.run(SSH + ["robot", "pkill -f '[s]hadow_cmd.py'; true"], capture_output=True, timeout=30)      # 지난 실험이 남긴 것이 있으면 끈다
        subprocess.run(SSH + ["laptop", "pkill -f '[l]aptop_relay.py'; true"], capture_output=True, timeout=30)
        (HERE / "out").mkdir(exist_ok=True)
        self.shadow_log = open(HERE / "out" / "link_robot.log", "ab")
        # -tt: 서버 쪽 ssh 가 끝나면 로봇의 프로그램도 함께 끝난다
        self.shadow = subprocess.Popen(SSH + ["-tt", "robot", f"source ~/labrunner/robot/env.sh && LR_SHADOW_QOS={self.qos} exec python3 -u ~/labrunner/robot/shadow_cmd.py"],
                                       stdin=subprocess.PIPE, stdout=self.shadow_log, stderr=subprocess.STDOUT)
        self.relay = subprocess.Popen(SSH + ["laptop", "source /opt/ros/jazzy/setup.bash && source ~/robot_env.sh > /dev/null 2>&1 && "
                                             f"LR_SHADOW_QOS={self.qos} exec python3 -u ~/labrunner/exp/laptop_relay.py"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.alive = True
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            if self.relay.poll() is not None or self.shadow.poll() is not None:
                break
            self.send(0.0, 0.0)
            time.sleep(0.2)
            if self.back >= 3:
                self.stats(reset=True)
                self.log(f"로봇까지 가는 길이 열렸습니다 ({time.monotonic() - t0:.0f}초). 로봇은 명령을 돌려보내기만 하고 움직이지 않습니다.")
                return
        self.close()
        raise RuntimeError("로봇까지 가는 길을 열지 못했습니다 (노트북 터널, 로봇 전원, Wi-Fi 를 확인하세요. 기록: exp/out/link_robot.log)")

    def close(self):
        self.alive = False
        with self.cond:
            self.cond.notify_all()
        if self.relay is not None:
            try:
                self.relay.stdin.close()
                self.relay.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.relay.kill()
        if self.shadow is not None:
            self.shadow.terminate()
            try:
                self.shadow.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.shadow.kill()
            subprocess.run(SSH + ["robot", "pkill -f '[s]hadow_cmd.py'; true"], capture_output=True, timeout=30)
            self.shadow_log.close()
        self.relay = self.shadow = None

    # ── 주고받기 ──
    def send(self, v, w):
        if self.mode == "local":
            self.sent += 1
            self.back += 1
            self.on_cmd(v, w)
            return
        now = time.monotonic()
        if self.mode == "emu":
            m = self.model
            with self.cond:
                self.seq += 1
                self.sent += 1
                if self.next_spike is None:
                    self.next_spike = now + self.rng.expovariate(m["spike"]["per_second"])
                if now >= self.next_spike:                 # 끊김: 이 동안 보낸 명령은 풀릴 때 한꺼번에 들어간다
                    self.hold_until = now + max(0.0, self.rng.choice(m["spike"]["gaps_s"]) - 0.1)
                    self.next_spike = now + self.rng.expovariate(m["spike"]["per_second"])
                if self.rng.random() < m["loss"]["per_command"]:
                    self.lost += 1
                    return
                d = (m["base"]["shift_ms"] + self.rng.lognormvariate(m["base"]["mu"], m["base"]["sigma"])) / 1000.0
                due = max(now + d, self.hold_until, self.last_due + 1e-4)       # 차례는 바뀌지 않는다 (reliable)
                self.last_due = due
                heapq.heappush(self.heap, (due, self.seq, v, w, now))
                self.cond.notify_all()
            return
        with self.lock:
            self.seq += 1
            self.sent += 1
            self.pending[self.seq] = now
            for s in [s for s, t in self.pending.items() if now - t > LOST_AFTER]:
                del self.pending[s]
                self.lost += 1
            line = json.dumps({"seq": self.seq, "v": round(v, 4), "w": round(w, 4)}) + "\n"
        try:
            self.relay.stdin.write(line)
            self.relay.stdin.flush()
        except (OSError, ValueError, AttributeError):
            self.alive = False

    def _read(self):
        relay = self.relay
        for line in relay.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            kind = d.get("type")
            if kind == "echo":
                now = time.monotonic()
                with self.lock:
                    if d["seq"] < 0:
                        self.trips += 1
                    else:
                        t = self.pending.pop(d["seq"], None)
                        if t is not None:
                            self.rtt.append(now - t)
                        if d.get("hop_ms") is not None:
                            self.hop.append(d["hop_ms"] / 1000.0)
                        self.back += 1
                        self.arrive.append(now)
                try:
                    self.on_cmd(float(d["v"]), float(d["w"]))
                except Exception as e:                      # 시뮬레이터가 잠깐 응답하지 않아도 읽기를 멈추지 않는다
                    self.log(f"돌아온 명령을 넣지 못했습니다: {e}")
            elif kind == "status":
                self.status = {k: v for k, v in d.items() if k != "type"}
            elif kind == "ready":
                self.robot_seen = bool(d.get("robot"))
        self.alive = False

    def _emulate(self):
        """(다른 스레드) 때가 된 명령을 on_cmd 로 넘긴다. 로봇 쪽 감시도 흉내 낸다: 0.6초 동안 명령이 없으면 0 속도를 한 번 넘긴다."""
        last_arrive, moving, tripped = time.monotonic(), False, False
        while self.alive:
            with self.cond:
                now = time.monotonic()
                wait = min(self.heap[0][0] - now, 0.05) if self.heap else 0.05
                if wait > 0:
                    self.cond.wait(wait)
                now = time.monotonic()
                item = heapq.heappop(self.heap) if self.heap and self.heap[0][0] <= now else None
            if item is None:
                if moving and not tripped and now - last_arrive > 0.6:
                    tripped = True
                    with self.lock:
                        self.trips += 1
                    self._deliver(0.0, 0.0)
                continue
            _due, _seq, v, w, t_sent = item
            with self.lock:
                self.rtt.append(now - t_sent)
                self.back += 1
                self.arrive.append(now)
            last_arrive, moving, tripped = now, bool(v or w), False
            self._deliver(v, w)

    def _deliver(self, v, w):
        try:
            self.on_cmd(float(v), float(w))
        except Exception as e:                              # 시뮬레이터가 잠깐 응답하지 않아도 멈추지 않는다
            self.log(f"명령을 넣지 못했습니다: {e}")

    def stats(self, reset=False):
        with self.lock:
            r = sorted(self.rtt)
            out = {"mode": self.mode, "qos": self.qos if self.mode == "robot" else None, "sent": self.sent, "back": self.back, "lost": self.lost, "watchdog_stops": self.trips}
            for name, vals in (("rtt_ms", r), ("laptop_robot_ms", sorted(self.hop))):
                if vals:
                    out[name] = {"median": round(statistics.median(vals) * 1000, 1), "mean": round(statistics.fmean(vals) * 1000, 1),
                                 "p95": round(vals[min(len(vals) - 1, int(len(vals) * 0.95))] * 1000, 1), "max": round(vals[-1] * 1000, 1)}
            # 멈춤: 명령을 이어 보내는 동안 돌아오는 것이 0.3초 넘게 끊긴 횟수와 가장 긴 길이
            gaps = [b - a for a, b in zip(self.arrive, self.arrive[1:]) if b - a > 0.3]
            out["stalls"] = {"count": len(gaps), "longest_s": round(max(gaps), 2) if gaps else 0.0}
            if self.status:
                out["robot"] = dict(self.status)
            if reset:
                self.rtt, self.hop, self.arrive, self.sent, self.back, self.lost, self.trips = [], [], [], 0, 0, 0, 0
        return out


def main():
    ap = argparse.ArgumentParser(description="로봇까지 가는 길을 재 본다 (로봇은 움직이지 않는다)")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--qos", default="reliable", choices=("reliable", "best_effort"), help="전달 방식 (robot/shadow_cmd.py 의 설명 참고)")
    a = ap.parse_args()
    got = []
    link = Link("robot", on_cmd=lambda v, w: got.append((time.monotonic(), v, w)), qos=a.qos)
    try:
        link.open()
        t0 = time.monotonic()
        while time.monotonic() - t0 < a.seconds:
            link.send(0.1, 0.0)                           # 0 이 아닌 값을 보내 로봇 쪽 감시도 함께 본다 (바퀴로는 가지 않는다)
            time.sleep(1.0 / a.hz)
        t_last = time.monotonic()
        time.sleep(2.0)                                   # 일부러 끊는다: 로봇의 감시가 0.6초 뒤 0 속도를 돌려보내야 한다
        zero = [g for g in got if g[0] > t_last + 0.4 and g[1] == 0.0]
        st = link.stats()
        print(json.dumps(st, ensure_ascii=False, indent=1))
        print("명령을 끊은 뒤 로봇의 감시가 낸 정지: " + ("0 속도가 돌아왔습니다" if zero else "돌아온 것이 없습니다"))
        ok = st["back"] >= st["sent"] * 0.95 and bool(zero)
        listeners = st.get("robot", {}).get("cmd_vel_listeners")
        print(f"로봇의 /cmd_vel 을 듣는 프로그램: {listeners}개 (0 이면 구동부가 꺼져 있다)")
        print("결과: " + ("길이 정상입니다" if ok else "문제가 있습니다"))
        return 0 if ok else 1
    finally:
        link.close()


if __name__ == "__main__":
    sys.exit(main())
