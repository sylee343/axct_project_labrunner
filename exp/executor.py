#!/usr/bin/env python3
"""말 한마디를 받아 로봇으로 끝까지 수행한다 (실행기, 서버에서 실행). 주행하며 scene graph 를 고치고, 고친 것으로 다시 추론한다.

    sim = Sim("http://127.0.0.1:8091")              실험 방식으로 켠 시뮬레이터 (sim/isaac/twin_view_test.py --exp)
    link = Link("emu", on_cmd=sim.cmd)              속도 명령이 로봇까지 갔다가 돌아오는 길 (exp/link.py. "robot" 이면 실제 통신)
    twin = LiveTwin("corridor_1")                   주행하며 고쳐 가는 scene graph (exp/twin_live.py). 심부름 사이에 이어 쓴다
    result = Mission(sim, link, twin=twin).run("1014호에 물건을 가져다 두고 와", goal={"unload_at": "P2", "end_at": "P1"})

흐름 (언어 모델에 묻는 때는 셋: 계획, 길 고치기, 남은 일 다시 계획)
  1. 계획: 언어 모델이 말을 scene graph 위의 계획으로 바꾼다 (llm/planner.py 의 plan). 검사기에 걸리면 한 번 고쳐 묻는다.
     scene graph 에 전에 본 물체가 남아 있으면 그것을 피한 계획이 처음부터 나온다.
  2. 동작을 차례로 한다. goto 는 scene graph 의 길을 따라 속도 명령을 낸다. 명령은 link 를 거쳐 로봇(시뮬레이터)으로 들어간다.
     wait_load / wait_unload 는 사람이 싣고 내리는 시간만큼 기다린다 (실험에서는 2초).
  3. 길 고치기: 가는 동안 라이다 한 바퀴마다 지도에 없는 물체를 찾는다 (exp/world.py). 갈 길을 막으면 scene graph 에 물체, 막힌 길,
     양옆 우회로를 넣고(twin.commit) 언어 모델에 가던 곳까지의 길만 다시 받는다 (planner.repair. 답이 짧아 빨리 온다).
     답을 기다리는 동안: 서 있는 물체면 1.2 m 앞까지는 계속 가고, 다가오는 물체면 바로 선다.
  4. 물체를 지나 도착하면 scene graph 를 정리해 남긴다 (twin.settle): 물체와 막힌 길, 우회로는 남고 로봇의 임시 지점은 지운다.
  5. 남은 일 다시 계획: 다음 이동을 시작하기 전에, 계획을 세운 뒤 scene graph 가 바뀌었으면 남은 동작을 다시 받는다 (planner.cont).
     돌아오는 길이 처음부터 물체를 피해 나온다. 로봇이 서 있는 동안 묻는다.
  6. 전에 본 물체의 자리가 비어 있는 것을 라이다로 보면 scene graph 에서 지운다 (twin.gone).
  7. 언제나: 바로 앞 22 cm 안에 무엇이 있으면 전진하지 않는다 (계산으로 하는 안전 정지).

twin.memory 가 거짓이면 4 에서 모두 잊고 5 를 하지 않는다 (견주기 위한 조건: 트윈을 갱신하지 않는 로봇).
로봇의 위치는 시뮬레이터가 알려 주는 값을 그대로 쓴다. 실제 로봇에서는 exp/robot_io.py 의 RealRobot 이 시뮬레이터와 통신의 자리에 들어가고,
위치는 라이다와 바퀴 기록으로 추정한 값이 온다 (exp/localize.py). 사람이 싣고 내리는 것은 handoff 로 준 함수가 기다린다 (없으면 2초 기다림으로 흉내 낸다).
속도 한계는 환경 변수 LABRUNNER_V_MAX, LABRUNNER_W_MAX 로 낮출 수 있다 (실제 주행의 첫 시험).
"""
import http.client
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "llm"))
sys.path.insert(0, str(HERE))
import planner  # noqa: E402
import world  # noqa: E402
from planner import scene_graph  # noqa: E402
from twin_live import LiveTwin  # noqa: E402

V_MAX = min(0.22, float(os.environ.get("LABRUNNER_V_MAX", "0.22")))      # 속도 한계 (m/s). 로봇의 한계 0.22 보다 높일 수는 없다
W_MAX = min(1.2, float(os.environ.get("LABRUNNER_W_MAX", "1.2")))        # (rad/s)
LOOKAHEAD = 0.35               # 길 위에서 이만큼 앞을 보고 간다 (m)
ARRIVE = 0.08                  # 목적 지점에 이만큼 다가가면 도착 (m)
HOLD = 1.2                     # 서 있는 물체 앞에서 답을 기다릴 때 이 거리에서 선다 (m)
HANDOFF_WAIT = 2.0             # 사람이 싣거나 내리는 데 걸리는 시간 (실험에서는 흉내, 초)
MAX_REPAIRS = 4
GONE_SCANS = 5                 # 기억한 물체의 자리가 이만큼 이어서 비어 보이면 없어진 것으로 본다 (라이다 0.5초)
OBSTACLE_SHAPES = {"box": ("box", 0.25, 0.25), "cart": ("box", 0.7, 0.3), "barrier": ("box", 1.15, 0.2), "person": ("cyl", 0.2, 0.2)}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LlmBrain:
    """계획을 언어 모델이 세운다 (llm/planner.py)."""
    name = "llm"

    def __init__(self, think=False):
        self.think = think

    def plan(self, command, graph, state, goal, msgs=None, remembered=False):
        return planner.plan(command, state=state, think=self.think, graph=graph, stream=True, msgs=msgs, remembered=remembered)

    def repair(self, graph, state, target, summary, going, goal, msgs=None):
        return planner.repair(graph, state, target, summary["event"], going=going, think=self.think, msgs=msgs)

    def cont(self, command, graph, state, done, steps, changes, goal, msgs=None):
        return planner.cont(command, graph, state, done, planner.rest_lines(steps, len(done) + 1, in_progress=False), changes, think=self.think, msgs=msgs,
                            steps=steps)


class GraphBrain:
    """견주기 위한 기준: 말을 해석하지 않고, 정해 준 목표(goal)를 scene graph 의 최단 경로 계산으로 푼다. 언어 모델을 쓰지 않는다.
    장애물을 만나면 지날 수 있는 우회로 가운데 가장 넓은 쪽으로 간다."""
    name = "graph"

    def _result(self, t0, plan_, problems):
        return {"plan": plan_, "problems": problems, "seconds": round(time.time() - t0, 4), "usage": {}, "content": "", "reasoning": "", "messages": []}

    def plan(self, command, graph, state, goal, msgs=None, remembered=False):
        t0 = time.time()
        at, steps, targets = state["robot"]["at"], [], []
        if goal.get("unload_at"):
            if not state["robot"].get("carrying"):
                steps.append({"skill": "wait_load", "item": "물건"})
            targets.append((goal["unload_at"], True))
        targets += [(v, False) for v in goal.get("visit", [])]
        if goal.get("end_at") and goal["end_at"] != (targets[-1][0] if targets else at):
            targets.append((goal["end_at"], False))
        for tgt, unload in targets:
            sp = scene_graph.shortest_path(graph, at, tgt, state)
            if sp is None:
                steps = None
                break
            steps.append({"skill": "goto", "target": tgt, "route": sp[0]})
            if unload:
                steps.append({"skill": "wait_unload", "item": "물건"})
            at = tgt
        p = {"intent": "deliver" if goal.get("unload_at") else "goto", "feasible": steps is not None, "reason": "최단 경로 계산", "ask_user": "", "steps": steps or []}
        return self._result(t0, p, planner.check_plan(graph, p, state) if p["feasible"] else [])

    def repair(self, graph, state, target, summary, going, goal, msgs=None):
        t0 = time.time()
        side = next((s for s in summary["sides"] if s["side"] == summary["best"]), None)
        rest = scene_graph.shortest_path(graph, side["a"], target, state) if side else None
        route = [state["robot"]["at"]] + rest[0] if rest else []
        p = {"moved_m": 0.0, "situation": "moving_obstacle" if summary["moving"] else "static_obstacle",
             "passable": [x for s in summary["sides"] if s["side"] in summary["acceptable"] for x in (s["a"], s["b"])], "feasible": bool(route), "route": route}
        return self._result(t0, p, planner.repair_problems(graph, p, state, target))

    def cont(self, command, graph, state, done, steps, changes, goal, msgs=None):
        t0 = time.time()
        at, out = state["robot"]["at"], []
        for s in steps:
            if s.get("skill") == "goto":
                sp = scene_graph.shortest_path(graph, at, s["target"], state)
                if sp is None:
                    out = None
                    break
                out.append({"skill": "goto", "target": s["target"], "route": sp[0]})
                at = s["target"]
            else:
                out.append(dict(s))
        p = {"feasible": out is not None, "reason": "최단 경로 계산", "steps": out or []}
        return self._result(t0, p, planner.check_plan(graph, p, state) if p["feasible"] else [])


class Sim:
    """시뮬레이터의 웹 주소로 주고받는다. 스레드마다 연결을 하나씩 둔다."""

    def __init__(self, url="http://127.0.0.1:8091"):
        u = urlparse(url)
        self.host, self.port = u.hostname, u.port
        self.local = threading.local()

    def _call(self, method, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        for attempt in (0, 1):
            c = getattr(self.local, "c", None)
            if c is None:
                c = self.local.c = http.client.HTTPConnection(self.host, self.port, timeout=5)
            try:
                c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
                return json.loads(c.getresponse().read())
            except (OSError, http.client.HTTPException, ValueError):
                c.close()
                self.local.c = None
                if attempt:
                    raise
        return None

    def obs(self):
        return self._call("GET", "/api/exp/obs")

    def cmd(self, v, w):
        self._call("POST", "/api/cmd", {"v": v, "w": w})

    def setup(self, robot, obstacles=()):
        """로봇과 장애물을 놓고, 그 배치로 잰 라이다가 나올 때까지 기다린다."""
        before = self.obs().get("setup", 0)
        self._call("POST", "/api/exp/setup", {"robot": list(robot), "obstacles": list(obstacles)})
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            time.sleep(0.15)
            o = self.obs()
            if o.get("setup", 0) > before and abs(o["scan"]["pose"][0] - robot[0]) < 0.05 and abs(o["scan"]["pose"][1] - robot[1]) < 0.05:
                return o
        raise RuntimeError("시뮬레이터가 새 배치를 받지 않았습니다")

    def change(self, obstacles=()):
        """로봇은 그대로 두고 장애물만 바꾼다 (주행 중에 물체를 치우거나 옮길 때)."""
        before = self.obs().get("setup", 0)
        self._call("POST", "/api/exp/setup", {"keep_robot": True, "obstacles": list(obstacles)})
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            time.sleep(0.1)
            if self.obs().get("setup", 0) > before:
                return
        raise RuntimeError("시뮬레이터가 장애물 변경을 받지 않았습니다")

    def record(self, name=None, view="chase"):
        """화면 녹화를 시작한다 (name 이 None 이면 끝낸다). 파일은 시뮬레이터의 --record-dir 아래 name.mp4."""
        return self._call("POST", "/api/exp/record", {"stop": True} if name is None else {"name": name, "view": view})


class Mission:
    def __init__(self, sim, link, twin=None, site="corridor_1", brain=None, log=None, time_limit=420.0, on_event=None, handoff=None):
        """handoff(kind, place, item) 을 주면 싣고 내리는 것을 그 함수가 끝날 때까지 기다린다 (사람이 확인을 누를 때까지 막고 있는 함수. 실제 주행용)."""
        self.sim, self.link, self.brain = sim, link, brain or LlmBrain()
        self.log = log or (lambda m: print(f"[exec] {m}", flush=True))
        self.time_limit, self.on_event, self.handoff = time_limit, on_event, handoff
        self.twin = twin or LiveTwin(site)
        d = Path(self.twin.site) if Path(self.twin.site).is_dir() else ROOT / "twin" / "sites" / self.twin.site
        self.smap = world.StaticMap(json.loads((d / "model.json").read_text(encoding="utf-8")))
        self.needs_width = scene_graph.by_robot_width(self.twin.base)
        # 복도의 길 (본 물체를 적는 범위. 방 안은 지도에 문 근처만 들어 있어 뺀다)
        corridor = {n["id"] for n in self.twin.base["nodes"] if n["type"] == "place" and (n.get("semantics") or {}).get("room") == "corridor"}
        self.lanes = [[tuple(q[:2]) for q in e["waypoints"]] for e in self.twin.base["edges"]
                      if e["type"] == "reachable" and e["from"] in corridor and e["to"] in corridor]

    # ── 기록 ──
    def note(self, kind, **data):
        ev = dict(data, kind=kind, sim_time=round(self.sim_t, 2), wall=round(time.monotonic() - self.t0, 2))
        self.events.append(ev)
        if self.on_event:
            try:
                self.on_event(ev, self)
            except Exception as e:                            # 실험 쪽 처리의 잘못으로 주행이 죽지 않게 한다
                self.log(f"on_event 오류: {type(e).__name__}: {e}")

    def llm_record(self, kind, r, extra=None):
        rec = {"kind": kind, "seconds": r["seconds"], "first": r.get("first"), "first_content": r.get("first_content"),
               "prompt_tokens": r["usage"].get("prompt_tokens"), "completion_tokens": r["usage"].get("completion_tokens"),
               "problems": r["problems"], "plan": r["plan"], "thinking_chars": len(r.get("reasoning") or ""), "sim_time": round(self.sim_t, 2),
               "epoch": [round(time.time() - r["seconds"], 2), round(time.time(), 2)], "lock_wait": r.get("lock_wait"), "rules": planner.RULES_VERSION, "model": r.get("model"), "format": r.get("format"), "tidied": r.get("tidied")}
        rec.update(extra or {})
        self.llm_calls.append(rec)
        return rec

    def snap(self, why):
        """scene graph 가 바뀐 때의 모습을 남긴다 (그림과 영상에 쓴다)."""
        self.twin_snaps.append(dict(self.twin.snapshot(), sim_time=round(self.sim_t, 2), why=why))

    def state(self):
        return {"robot": {"at": self.place, "carrying": self.carrying, "needs_width_m": self.needs_width}}

    # ── 시뮬레이터 읽기 ──
    def next_scan(self, wait=0.5):
        """새 라이다가 나올 때까지 기다렸다가 관측을 준다."""
        t0 = time.monotonic()
        while True:
            ob = self.sim.obs()
            sc = ob.get("scan") or {}
            if sc.get("seq", 0) != self.scan_seq or time.monotonic() - t0 > wait:
                break
            time.sleep(0.02)
        self.scan_seq = sc.get("seq", 0)
        self.sim_t = sc.get("sim_time", self.sim_t) - self.sim_t0
        self.pose = tuple(sc["pose"])
        self.rtf.append(ob.get("rtf") or 0.0)
        x, y, _yaw = self.pose
        self.min_static = min(self.min_static, float(self.smap.clear(x, y)) - 0.089)
        for name, o in (ob.get("obstacles") or {}).items():
            shape, hx, hy = OBSTACLE_SHAPES.get(name, ("cyl", 0.2, 0.2))
            dx, dy = abs(x - o["pos"][0]), abs(y - o["pos"][1])
            gap = math.hypot(dx, dy) - hx if shape == "cyl" else math.hypot(max(dx - hx, 0.0), max(dy - hy, 0.0))
            self.min_obstacle = min(self.min_obstacle, gap - 0.089)
        if self.scan_seq % 5 == 0:
            self.traj.append([round(self.sim_t, 2), round(x, 3), round(y, 3), round(self.pose[2], 3)])
        return ob

    def front_blocked(self, scan):
        """바로 앞(몸체 앞 22 cm, 폭 25 cm)에 무엇이 있는가."""
        r = np.asarray(scan["ranges"], float)
        a = np.arange(len(r)) * (2 * math.pi / len(r))
        xr, yr = world.LIDAR_X + r * np.cos(a), r * np.sin(a)
        return bool(((r > 0.05) & (xr > 0.045) & (xr < 0.265) & (np.abs(yr) < 0.125)).any())

    # ── 길 따라가기 ──
    def pursue(self, pts, dist, prog):
        x, y, yaw = self.pose
        j0 = int(np.searchsorted(dist, prog))
        lo, hi = max(0, j0 - 4), min(len(pts), j0 + 40)
        j = lo + int(((pts[lo:hi] - [x, y]) ** 2).sum(axis=1).argmin())
        prog = max(prog, float(dist[j]))
        remain = float(dist[-1]) - prog
        if remain < ARRIVE:
            return 0.0, 0.0, prog, True
        tgt = pts[min(len(pts) - 1, int(np.searchsorted(dist, prog + LOOKAHEAD)))]
        err = wrap(math.atan2(tgt[1] - y, tgt[0] - x) - yaw)
        w = max(-W_MAX, min(W_MAX, 2.2 * err))
        v = V_MAX * max(0.0, math.cos(err)) if abs(err) < 0.9 else 0.0       # 많이 틀어져 있으면 제자리에서 먼저 돈다
        return min(v, max(0.06, 0.8 * remain)), w, prog, False

    def idle(self, seconds):
        """그 자리에 서 있는다 (0 속도를 계속 보낸다). 닿으면 거짓."""
        self.next_scan()                                       # 시계를 지금으로 맞춘다 (언어 모델의 답을 기다리는 동안에는 라이다를 읽지 않았다)
        end = self.sim_t + seconds
        while self.sim_t < end:
            ob = self.next_scan()
            self.link.send(0.0, 0.0)
            if ob.get("touches"):
                return False
        return True

    def wait_handoff(self, kind, item, limit=300.0):
        """사람이 싣거나 내릴 때까지 그 자리에 서 있는다. 끝났으면 참. 실제 주행에서는 확인을 기다리고(시간 한도는 재지 않는 시간이다), 시뮬레이션에서는 2초를 기다린다."""
        if self.handoff is None:
            return self.idle(HANDOFF_WAIT)
        box = {}

        def ask():
            try:
                box["ok"] = self.handoff(kind, self.place, item) is not False
            except Exception as e:
                box["ok"], box["error"] = False, f"{type(e).__name__}: {e}"

        th = threading.Thread(target=ask, daemon=True)
        th.start()
        t0 = time.monotonic()
        t_sim = self.sim_t
        while th.is_alive() and time.monotonic() - t0 < limit and self.link.alive:
            self.next_scan()
            self.link.send(0.0, 0.0)
        self.time_limit += self.sim_t - t_sim                 # 사람을 기다린 시간은 심부름의 시간 한도에서 뺀다
        return bool(box.get("ok")) and self.link.alive

    def handled(self, tr, leg):
        """이 물체 때문에 길을 고칠 필요가 없는가.
        scene graph 에 있는 물체이고 로봇이 그 물체의 우회로 위에 있으면 고치지 않는다 (좁은 우회로에서는 물체가 길 가까이에 보인다).
        이번 심부름에서 이미 비켜 간 움직이는 물체도 고치지 않는다 (번호가 바뀌어도 있을 법한 자리에 있으면 같은 물체로 본다)."""
        for t in self.twin.things.values():
            lane = {p for sd in t["sides"] for p in (sd["a"], sd["b"])}
            if math.hypot(tr["x"] - t["xy"][0], tr["y"] - t["xy"][1]) < 0.8 + t["width"] / 2 and (leg[1] in lane or leg[2] in lane):
                return True
        if tr["id"] in self.handled_ids:
            return True
        for h in self.handled_list:
            dt = self.sim_t - h["t"]
            if math.hypot(h["vx"], h["vy"]) > world.MOVING and \
                    math.hypot(tr["x"] - (h["x"] + h["vx"] * dt), tr["y"] - (h["y"] + h["vy"] * dt)) < 0.8 + 0.3 * abs(dt) * math.hypot(h["vx"], h["vy"]):
                self.handled_ids.add(tr["id"])
                return True
        return False

    def watch_remembered(self, scan):
        """scene graph 에 남아 있는 물체의 자리를 지금 라이다로 본다. 비어 있으면 지운다. 지운 물체들의 기록을 돌려준다."""
        removed = []
        for oid in self.twin.remembered():
            t = self.twin.things[oid]
            seen = world.look_for(scan, t["xy"], t["width"])
            if seen == "gone":
                self.gone_n[oid] = self.gone_n.get(oid, 0) + 1
                if self.gone_n[oid] >= GONE_SCANS:
                    removed.append(self.twin.gone(oid, time.time()))
                    self.note("twin_gone", obstacle=oid, text=self.twin.history[-1]["text"])
                    self.snap("gone")
            elif seen == "there":
                self.gone_n[oid] = 0
                self.twin.seen(oid, time.time())
        return removed

    def note_sights(self, scan, path):
        """길을 막지는 않지만 지도에 없는, 서 있는 물체를 트윈에 '본 물체'로 적는다. 적어 둔 것의 자리가 비어 있으면 지운다.
        길과 계획은 건드리지 않는다 (막는 물체는 길 고치기가 다룬다). 바뀐 것이 있으면 참."""
        if not self.twin.memory or not self.lanes:
            return False
        changed, now = False, time.time()
        for sg in world.sightings(self.tracker.confirmed(self.sim_t), self.sim_t, self.pose, self.lanes, list(self.twin.things.values()), path):
            oid, new = self.twin.sight(sg["xy"], sg["size"], now)
            self.gone_n.pop(oid, None)
            if new:
                changed = True
                self.note("sighted", obstacle=oid, xy=sg["xy"], size=sg["size"], points=sg["n"], text=self.twin.history[-1]["text"])
        for oid, o in list(self.twin.sights.items()):
            seen = world.look_for(scan, o["xy"], max(o["size"]))
            if seen == "gone":
                self.gone_n[oid] = self.gone_n.get(oid, 0) + 1
                if self.gone_n[oid] >= GONE_SCANS and self.twin.unsight(oid, now):
                    changed = True
                    self.note("sight_gone", obstacle=oid, text=self.twin.history[-1]["text"])
            elif seen == "there":
                self.gone_n[oid] = 0
        if changed:
            self.snap("sighted")
        return changed

    def gather_shapes(self, clusters):
        """scene graph 에 있는 (서 있는) 물체에 맞은 라이다 점을 모은다. 지나가는 동안 옆면과 뒷면이 차례로 보인다: 도착하면 measure_shapes 가 그것으로 크기를 잰다."""
        x, y, _ = self.pose
        for oid, t in self.twin.things.items():
            if t.get("moving") or math.hypot(t["xy"][0] - x, t["xy"][1] - y) > 5.0:
                continue
            gate = max(t["width"], t["depth"]) / 2 + 0.45
            cells = self.shape_pts.setdefault(oid, set())
            for c in clusters:
                near = np.hypot(c["pts"][:, 0] - t["xy"][0], c["pts"][:, 1] - t["xy"][1]) < gate
                if near.any():
                    cells.update(map(tuple, np.round(c["pts"][near] / 0.02).astype(int).tolist()))

    def measure_shapes(self):
        """모은 점으로 물체의 바닥 윤곽을 재서 scene graph 에 적는다. 적은 것이 있으면 참."""
        changed = False
        for oid, cells in self.shape_pts.items():
            t = self.twin.things.get(oid)
            if t is None or len(cells) < 25 or t["edge"][0] not in self.twin.geo[0] or t["edge"][1] not in self.twin.geo[0]:
                continue
            pts = np.array(sorted(cells), float) * 0.02
            fp = world.footprint(pts, self.twin.geo[0][t["edge"][0]], self.twin.geo[0][t["edge"][1]], self.smap.phi)
            before = [t["width"], t["depth"]]
            if self.twin.measure(oid, fp, time.time()):
                changed = True
                self.note("measured", obstacle=oid, width=fp["width"], depth=fp["depth"], faces=fp["faces"], points=fp["points"], before=before, text=self.twin.history[-1]["text"])
        if changed:
            self.snap("measured")
        return changed

    def think_repair(self, cand, target, going):
        """(다른 스레드에서) 언어 모델에 가던 곳까지의 길을 다시 받는다. cand 는 본 물체를 넣은 scene graph (아직 트윈에 넣지 않았다)."""
        try:
            g2, _geo2, summ = cand
            state = {"robot": {"at": summ["robot_place"], "carrying": self.carrying, "needs_width_m": self.needs_width}}
            r = self.brain.repair(g2, state, target, summ, going, self.goal)
            # 모델에 준 것을 그대로 남긴다 (같은 상황을 다른 모델에 다시 물어볼 수 있게)
            rec = self.llm_record("repair", r, {"summary": summ, "input": {"state": state, "target": target, "going": going, "graph": g2}})
            if r["problems"] and r["plan"] is not None and r["messages"]:
                r = self.brain.repair(g2, state, target, summ, going, self.goal, msgs=planner.retry_messages(r["messages"], r["content"], r["problems"]))
                rec = self.llm_record("repair_retry", r, {"summary": summ})
            self.pending = {"cand": cand, "result": r, "record": rec}
        except Exception as e:                                # 서버가 죽었거나 답이 오지 않았다
            self.pending = {"cand": cand, "error": f"{type(e).__name__}: {e}"}

    def goto(self, step, index):
        """길을 따라 간다. "arrived" | "repaired"(길을 고쳤다) | "twin_changed"(가던 길이 scene graph 에서 지워졌다) | 실패 까닭(글)."""
        route = [x for i, x in enumerate(step.get("route") or []) if i == 0 or x != (step.get("route") or [])[i - 1]]      # 같은 지점이 이어 나오면 하나로
        geo = self.twin.geo
        try:
            poly = world.route_polyline(geo, route)
        except (KeyError, IndexError) as e:                    # 검사를 통과한 길인데 모양을 찾지 못했다 (있어서는 안 되는 일. 죽지 않고 알린다)
            self.note("route_error", error=str(e), route=route)
            return "route_invalid"
        if self.rejoin:                                        # 길을 고친 직후: 로봇이 그사이 조금 움직였으면 지금 자리에서 잇는다
            poly[0] = self.pose[:2]
            self.rejoin = False
        self.cur = {"target": step.get("target"), "route": route, "poly": [[round(float(q[0]), 3), round(float(q[1]), 3)] for q in poly]}      # 보는 화면용: 지금 따라가는 길
        pts, dist = world.resample(poly)
        legs, acc = [], 0.0                                    # 길의 구간마다 (끝나는 거리, U, V, 곧은가)
        for a, b in zip(route, route[1:]):
            seg = world.route_polyline(geo, [a, b])
            acc += world.plen(seg if legs else [poly[0]] + seg[1:])
            legs.append((acc, a, b, len(seg) == 2))
        prog, last_prog_t, last_prog = 0.0, self.sim_t, 0.0
        thinking = None
        while True:
            ob = self.next_scan()
            scan = ob["scan"]
            if ob.get("touches"):
                self.link.send(0.0, 0.0)
                self.note("contact", what=ob["touches"][-1]["what"], pos=ob["touches"][-1]["pos"])
                return "collision"
            if self.sim_t > self.time_limit:
                self.link.send(0.0, 0.0)
                return "timeout"
            if not self.link.alive:
                return "link_down"
            v, w, prog, arrived = self.pursue(pts, dist, prog)
            removed = self.watch_remembered(scan)
            if removed and thinking is None and any(p not in self.twin.geo[0] for p in route):
                # 가던 길의 우회 지점이 scene graph 에서 지워졌다 (물체가 없어졌다): 그 자리에 서서 남은 일을 다시 계획하게 한다
                self.link.send(0.0, 0.0)
                self.place = self.twin.locate_robot(self.pose[:2], removed[0]["edge"], time.time())
                self.snap("located")
                return "twin_changed"

            # 지도에 없는 물체
            clusters = world.find_clusters(self.smap, scan)
            self.tracker.update(self.sim_t, clusters)
            self.gather_shapes(clusters)
            block = None
            for tr in self.tracker.confirmed(self.sim_t):
                d = world.blocking(tr, pts, dist, prog)
                if d is not None and (block is None or d < block[1]):
                    block = (tr, d)
            try:
                self.note_sights(scan, (pts, dist, prog))      # 길을 막지 않는 물체도 트윈에 적는다 (보는 화면과 기억용)
            except Exception as e:                            # 적다가 난 잘못으로 주행이 죽지 않게 한다
                self.log(f"note_sights 오류: {type(e).__name__}: {e}")
            leg_now = next((lg for lg in legs if prog <= lg[0]), legs[-1])
            if thinking is None and block and not self.handled(block[0], leg_now) and self.repairs < MAX_REPAIRS:
                tr, d = block
                leg_obs = next((lg for lg in legs if prog + d <= lg[0]), legs[-1])
                if leg_now is leg_obs and leg_now[3] and leg_now[1] in self.twin.geo[0] and leg_now[2] in self.twin.geo[0]:
                    # 로봇과 물체가 같은 곧은 구간에 있을 때 길을 고친다
                    self.repairs += 1
                    vx, vy = world.velocity(tr)
                    x, y, _ = self.pose
                    coming = math.hypot(vx, vy) > world.MOVING and (vx * (x - tr["x"]) + vy * (y - tr["y"])) > 0
                    going = f"{index}번 동작 goto {step.get('target')} 을 하던 중, {leg_now[1]} 를 지나 {leg_now[2]} 로 가고 있었다"
                    cand = self.twin.candidate(leg_now[1], leg_now[2], (x, y), tr, self.smap, self.needs_width)
                    self.pending = None
                    thinking = {"track": tr["id"], "since": self.sim_t, "coming": coming, "held": 0.0, "dist": d}
                    self.note("obstacle_seen", ahead_m=round(d, 2), speed=round(math.hypot(vx, vy), 2), coming=coming, truth=ob.get("obstacles"),
                              obstacle=cand[2]["obstacle"], sides=cand[2]["sides"])
                    if coming or math.hypot(vx, vy) > world.MOVING:
                        self.handled_ids.add(tr["id"])
                        self.handled_list.append({"t": self.sim_t, "x": tr["x"], "y": tr["y"], "vx": vx, "vy": vy})
                    threading.Thread(target=self.think_repair, args=(cand, step.get("target"), going), daemon=True).start()

            if thinking is not None:
                d_now = block[1] if block and block[0]["id"] == thinking["track"] else None
                if thinking["coming"] or (d_now is not None and d_now <= HOLD):
                    v, w = 0.0, 0.0
                    thinking["held"] += 0.1
                if self.pending is not None:
                    p, self.pending = self.pending, None
                    self.hold_s += thinking["held"]
                    summ = p["cand"][2]
                    self.twin.commit(p["cand"], time.time())           # 본 것은 답과 상관없이 scene graph 에 넣는다
                    self.place = summ["robot_place"]
                    self.snap("added")
                    if "error" in p:
                        self.link.send(0.0, 0.0)
                        self.note("repair_error", error=p["error"])
                        return "llm_error"
                    r = p["result"]
                    waited = round(self.sim_t - thinking["since"], 2)
                    p["record"].update(waited_sim_s=waited, held_s=round(thinking["held"], 1))
                    self.note("repaired", waited_s=waited, held_s=round(thinking["held"], 1), problems=r["problems"], seconds=p["record"]["seconds"],
                              situation=(r["plan"] or {}).get("situation"), feasible=(r["plan"] or {}).get("feasible"), route=(r["plan"] or {}).get("route"))
                    if r["plan"] is None or r["problems"]:
                        self.link.send(0.0, 0.0)
                        return "repair_invalid"
                    if not r["plan"]["feasible"] or not r["plan"]["route"]:
                        self.link.send(0.0, 0.0)
                        self.blocked_reason = f"{summ['obstacle']} 가 길을 막고 있고 지날 수 있는 우회로가 없다"
                        return "reported_blocked"
                    self.new_route = r["plan"]["route"]
                    self.rejoin = True
                    return "repaired"
            elif arrived:
                self.link.send(0.0, 0.0)
                return "arrived"

            if v > 0 and self.front_blocked(scan):             # 안전 정지: 전진만 막는다 (도는 것은 둔다)
                v = 0.0
                self.safety_stops += 1
            self.link.send(v, w)
            if prog > last_prog + 0.03 or thinking is not None:
                last_prog, last_prog_t = prog, self.sim_t
            elif self.sim_t - last_prog_t > 25.0:
                self.link.send(0.0, 0.0)
                return "stuck"

    def reinfer(self, steps, changes):
        """계획을 세운 뒤 scene graph 가 바뀌었다: 남은 동작을 다시 받는다 (로봇은 서 있다). changes 는 바뀐 점(글의 목록).
        새 동작 목록 또는 실패 까닭(글)을 준다."""
        g = self.twin.graph_now(time.time())
        state = self.state()
        t_start = self.sim_t
        box = {}

        def ask():
            try:
                r = self.brain.cont(self.command, g, state, self.done_text, steps, changes, self.goal)
                rec = self.llm_record("continue", r, {"changes": changes, "input": {"command": self.command, "state": state, "done": list(self.done_text),
                                                                                  "steps": steps, "graph": g}})
                if r["problems"] and r["plan"] is not None and r["messages"]:
                    r = self.brain.cont(self.command, g, state, self.done_text, steps, changes, self.goal,
                                        msgs=planner.retry_messages(r["messages"], r["content"], r["problems"]))
                    rec = self.llm_record("continue_retry", r)
                box.update(r=r, rec=rec)
            except Exception as e:
                box.update(error=f"{type(e).__name__}: {e}")

        th = threading.Thread(target=ask, daemon=True)
        th.start()
        while th.is_alive():                                   # 답을 기다리는 동안 그 자리에 서 있는다
            self.next_scan()
            self.link.send(0.0, 0.0)
        if "error" in box:
            self.note("continue_error", error=box["error"])
            return "llm_error"
        r = box["r"]
        box["rec"]["waited_sim_s"] = round(self.sim_t - t_start, 2)
        self.note("continued", seconds=box["rec"]["seconds"], problems=r["problems"], feasible=(r["plan"] or {}).get("feasible"),
                  routes=[s.get("route") for s in (r["plan"] or {}).get("steps", []) if s.get("skill") == "goto"])
        if r["plan"] is None or r["problems"]:
            return "continue_invalid"
        if not r["plan"]["feasible"] or not r["plan"]["steps"]:
            self.blocked_reason = r["plan"].get("reason", "")
            return "reported_blocked"
        return r["plan"]["steps"]

    # ── 한 번의 심부름 ──
    def run(self, command, start="P1", goal=None, carrying=None):
        """말 한마디를 끝까지 수행한다. 결과 사전을 준다 (outcome, success, 시간, 언어 모델 호출, 통신, 지나간 길, scene graph 가 바뀐 기록)."""
        self.command, self.goal = command, goal or {}
        self.t0 = time.monotonic()
        self.events, self.llm_calls, self.traj, self.rtf, self.twin_snaps, self.routes = [], [], [], [], [], []
        self.sim_t, self.sim_t0, self.scan_seq = 0.0, 0.0, -1
        self.min_static = self.min_obstacle = 9.9
        self.tracker = world.Tracker()
        self.handled_ids, self.handled_list, self.gone_n = set(), [], {}
        self.repairs, self.safety_stops, self.hold_s = 0, 0, 0.0
        self.pending, self.rejoin, self.new_route, self.blocked_reason = None, False, None, ""
        self.shape_pts = {}                                    # 물체마다 모은 라이다 점 (2 cm 칸)
        self.cur, self.doing = None, None                      # 보는 화면용: 지금 따라가는 길, 지금 하는 동작 (번호, 동작 목록)
        self.place, self.carrying, self.done_text, self.handoffs, self.arrivals = start, carrying, [], [], []
        self.link.stats(reset=True)
        ob = self.sim.obs()
        self.sim_t0 = ob["scan"]["sim_time"]
        self.next_scan()
        v0, h0 = self.twin.version, len(self.twin.history)
        remembered = self.twin.remembered()
        self.snap("start")

        outcome = self.execute()
        for _ in range(3):
            self.link.send(0.0, 0.0)
            time.sleep(0.1)
        self.next_scan()
        self.measure_shapes()
        if self.twin.settle(time.time()):                      # 가다가 끝난 심부름(못 간다고 알림 등)에서 본 것도 남긴다
            self.snap("settled")
        g = self.goal
        ok = outcome == "done" and self.place == g.get("end_at", self.place)
        if g.get("unload_at"):
            ok = ok and ("wait_unload", g["unload_at"]) in self.handoffs
        if g.get("load_at"):
            ok = ok and ("wait_load", g["load_at"]) in self.handoffs
        if g.get("visit"):                                    # 들러야 하는 곳을 차례대로 들렀는가
            it = iter(self.arrivals)
            ok = ok and all(any(a == v for a in it) for v in g["visit"])
        if g.get("expect"):                                   # 못 간다고 알리는 것이 옳은 문제
            ok = outcome == g["expect"]
        end = self.twin.geo[0].get(g.get("end_at") or "", None)
        if ok and end and outcome == "done":
            ok = math.hypot(self.pose[0] - end[0], self.pose[1] - end[1]) < 0.25
        return {"command": command, "outcome": outcome, "success": bool(ok), "sim_seconds": round(self.sim_t, 1), "wall_seconds": round(time.monotonic() - self.t0, 1),
                "sim_t0": round(self.sim_t0, 3), "final_place": self.place, "final_pose": [round(v, 3) for v in self.pose], "handoffs": self.handoffs,
                "arrivals": self.arrivals, "routes": self.routes, "repairs": self.repairs,
                "safety_stops": self.safety_stops, "hold_seconds": round(self.hold_s, 1), "blocked_reason": self.blocked_reason,
                "min_clear_static_m": round(self.min_static, 3), "min_clear_obstacle_m": round(self.min_obstacle, 3) if self.min_obstacle < 9 else None,
                "rtf_min": round(min(self.rtf), 3) if self.rtf else None, "rtf_mean": round(sum(self.rtf) / len(self.rtf), 3) if self.rtf else None,
                "llm": self.llm_calls, "link": self.link.stats(), "events": self.events, "traj": self.traj,
                "twin": {"memory": self.twin.memory, "version_start": v0, "version_end": self.twin.version, "remembered_start": remembered,
                         "remembered_end": self.twin.remembered(), "history": self.twin.history[h0:], "snapshots": self.twin_snaps}}

    def execute(self):
        remembered = bool(self.twin.remembered())
        state = self.state() if remembered else {"robot": {"at": self.place, "carrying": self.carrying}}      # 전에 본 물체가 없으면 1차 실험과 같은 글이 된다
        g = self.twin.graph_now(time.time())
        try:
            r = self.brain.plan(self.command, g, state, self.goal, remembered=remembered)
            self.llm_record("plan", r, {"remembered": remembered, "input": {"command": self.command, "state": state, "graph": g}})
            if r["problems"] and r["plan"] is not None and r["messages"]:
                r = self.brain.plan(self.command, g, state, self.goal, msgs=planner.retry_messages(r["messages"], r["content"], r["problems"]))
                self.llm_record("plan_retry", r)
        except Exception as e:
            self.note("plan_error", error=f"{type(e).__name__}: {e}")
            return "llm_error"
        if r["plan"] is None or r["problems"]:
            return "plan_invalid"
        if not r["plan"]["feasible"] or not r["plan"]["steps"]:
            self.blocked_reason = r["plan"].get("reason", "")
            return "refused"
        steps, i = [dict(s) for s in r["plan"]["steps"]], 0      # 기록에 남은 계획은 그대로 두고 사본을 고쳐 쓴다
        planned_at = self.twin.version
        self.note("plan", steps=[[s.get("skill"), s.get("target") or s.get("item") or ""] for s in steps],
                  routes=[s.get("route") for s in steps if s.get("skill") == "goto"])
        while i < len(steps):
            s = steps[i]
            k = s.get("skill")
            self.doing = (i, steps)
            if k == "goto":
                changes = None
                if self.twin.memory and self.twin.version != planned_at:      # 계획을 세운 뒤 scene graph 가 바뀌었다: 남은 일을 다시 추론한다
                    changes = self.twin.changes_since(planned_at)
                elif self.twin.memory:
                    # 판 번호는 그대로인데 계획의 길을 쓸 수 없게 된 경우: 로봇이 떠난 임시 지점(R)이 지워졌는데 계획이 그 지점을 지나게 되어 있다
                    ok, why = scene_graph.check_route(self.twin.graph, s.get("route") or [], self.state())
                    if not ok:
                        changes = [f"계획에 있던 길을 지금 scene graph 에서 쓸 수 없다: {why}. (로봇이 떠난 임시 지점은 지워진다.)"]
                if changes:
                    res = self.reinfer(steps[i:], changes)
                    if isinstance(res, str):
                        return res
                    steps, i, planned_at = [dict(s) for s in res], 0, self.twin.version
                    continue
                res = self.goto(s, len(self.done_text) + 1)
                if res == "repaired":
                    steps[i] = dict(s, route=self.new_route)
                    planned_at = self.twin.version
                    continue
                if res == "twin_changed":                      # 위에서 남은 일을 다시 추론한다
                    self.routes.append({"route": s.get("route"), "result": res, "sim_time": round(self.sim_t, 2)})
                    continue
                self.routes.append({"route": s.get("route"), "result": res, "sim_time": round(self.sim_t, 2)})
                if res != "arrived":
                    return res
                self.place = s.get("target")
                self.arrivals.append(self.place)
                self.done_text.append(f"{len(self.done_text) + 1}. goto {self.place} (도착)")
                self.twin.mark_driven(s.get("route") or [])
                self.measure_shapes()                          # 지나오며 본 물체의 크기를 잰다 (정리하기 전에)
                if self.twin.settle(time.time()):
                    self.snap("settled")
                    if not self.twin.memory:
                        self.handled_ids, self.handled_list = set(), []
                self.note("arrived", place=self.place)
            elif k in ("wait_load", "wait_unload"):
                if not self.wait_handoff(k, s.get("item") or "물건"):
                    return "collision" if self.handoff is None else ("link_down" if not self.link.alive else "handoff_timeout")
                self.carrying = (s.get("item") or "물건") if k == "wait_load" else None
                self.handoffs.append((k, self.place))
                self.done_text.append(f"{len(self.done_text) + 1}. {k} {s.get('item') or '물건'} (끝남, {self.place} 에서)")
                self.note(k, place=self.place)
            elif k == "wait":
                if not self.idle(min(float(s.get("seconds") or 0.0), 10.0)):
                    return "collision"
                self.done_text.append(f"{len(self.done_text) + 1}. wait (끝남)")
            else:                                             # say 는 기록만 한다
                self.note("say", text=s.get("text", ""))
                self.done_text.append(f"{len(self.done_text) + 1}. say (끝남)")
            i += 1
        return "done"
