#!/usr/bin/env python3
"""3차 실험(언어 모델의 응답을 빠르게 하기)의 문제 세트를 만든다 (서버에서 실행. axct_project 의 python).

    python exp/gen_r3.py [--sim http://127.0.0.1:8091] [--out exp/cases_r3.json]

먼저 켜 둘 것: 시뮬레이터 (bash sim/isaac/run_twin_view.sh --site corridor_1 --exp --port 8091 --no-video). 언어 모델과 통신은 쓰지 않는다.

2차 실험의 벤치는 주행 기록에 남은 순간 40개(길 고치기 23, 남은 일 다시 계획 9, 기억이 있는 계획 8)뿐이라 성공률의 눈금이 거칠었다.
여기서는 같은 프로그램(exp/world.py, exp/twin_live.py)으로 상황을 더 만든다.
  repair    로봇과 장애물을 시뮬레이터에 놓고 라이다로 본 것을 실행기와 같은 순서(묶기 → 따라가기 → 막는지 보기 → scene graph 에 넣기)로 처리한다.
            로봇을 몰고 가지 않고 물체 앞 2.5 ~ 3.9 m 에 세워 둔 채 본다 (움직이는 물체는 멀리서 다가오게 한다).
  continue  그 상황에서 기준 답(가장 넓은 쪽)으로 지나가 도착했다고 보고 scene graph 를 정리한 뒤, 남은 동작을 다시 받는 순간을 만든다.
            기억한 물체가 치워진 것을 우회로 위에서 알아챈 순간(로봇이 임시 지점에 선다)도 만든다.
  plan_mem  물체가 남은 scene graph 로 새 명령을 받는 순간.
  plan      물체가 없는 scene graph 로 왕복 심부름의 말 스무 가지 (exp/plan_bench.py 와 같다).
2차 실험의 기록에서 뽑은 40개(exp/out/r2_graph, r2_graph_off)도 함께 넣는다 (id 가 r2: 로 시작).
문제마다 옳은 답의 기준(가장 넓은 쪽, 움직이는가, 갈 수 있는가)은 계산으로 구해 함께 적는다. 기준 답이 검사를 통과하는지도 여기서 확인한다.
"""
import argparse
import copy
import glob
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import executor  # noqa: E402
import world  # noqa: E402
from executor import planner, scene_graph  # noqa: E402
from plan_bench import SAYINGS  # noqa: E402
from twin_live import LiveTwin  # noqa: E402

OVERLAY = json.loads((HERE / "overlay_r2.json").read_text(encoding="utf-8"))
BRAIN = executor.GraphBrain()
SAY = "1014호에 물건을 가져다 두고 와"
NORTH = "복도 북쪽 끝까지 가서 둘러보고 돌아와"
ROUND = {"load_at": "P1", "unload_at": "P2", "end_at": "P1"}


def detect(sim, smap, twin, u, v, obstacle, ahead, needs_width, wait=14.0):
    """로봇을 길 u→v 위, 물체 앞 ahead 미터에 세우고 라이다로 본다. 실행기의 goto 와 같은 순서로 처리해 (cand, 본 것의 요약)을 준다.
    obstacle 은 {"id", "pos": [x, y], "vel": [vx, vy](없어도 된다)}. 물체가 길을 막지 않으면 None."""
    U, V = twin.geo[0][u], twin.geo[0][v]
    L = math.hypot(V[0] - U[0], V[1] - U[1])
    e = ((V[0] - U[0]) / L, (V[1] - U[1]) / L)
    m_obs = (obstacle["pos"][0] - U[0]) * e[0] + (obstacle["pos"][1] - U[1]) * e[1]      # 물체의 자리 (U 에서부터의 거리)
    m_rob = max(0.0, m_obs - ahead)
    pose = (U[0] + e[0] * m_rob, U[1] + e[1] * m_rob, math.atan2(e[1], e[0]))
    sim.setup(pose, [obstacle])
    pts, dist = world.resample([U, V])
    tracker, seq, t0 = world.Tracker(), -1, None
    while True:
        ob = sim.obs()
        sc = ob["scan"]
        if sc["seq"] == seq:
            time.sleep(0.02)
            continue
        seq = sc["seq"]
        t0 = sc["sim_time"] if t0 is None else t0
        t = sc["sim_time"] - t0
        if t > wait:
            return None
        tracker.update(t, world.find_clusters(smap, sc))
        block = None
        for tr in tracker.confirmed(t):
            d = world.blocking(tr, pts, dist, m_rob)
            if d is not None and (block is None or d < block[1]):
                block = (tr, d)
        if block and block[0]["seen"] - block[0]["hist"][0][0] >= 1.05:        # 실제 주행에서는 멀리서부터 따라온 물체다: 1초 넘게 본 뒤에 묻는다
            tr, d = block
            x, y = sc["pose"][:2]
            vx, vy = world.velocity(tr)
            cand = twin.candidate(u, v, (x, y), tr, smap, needs_width)
            return cand, {"ahead_m": round(d, 2), "speed": round(math.hypot(vx, vy), 2), "truth": ob.get("obstacles")}


def reference(cand, target, carrying, needs_width):
    """기준 답(가장 넓은 쪽으로 가는 길)과 그것이 검사를 통과하는지."""
    g2, _geo, summ = cand
    state = {"robot": {"at": summ["robot_place"], "carrying": carrying, "needs_width_m": needs_width}}
    r = BRAIN.repair(g2, state, target, summ, "", {})
    return state, r["plan"], r["problems"]


def done_lines(steps, start):
    """steps 를 모두 마쳤을 때의 '끝난 일' 목록 (실행기와 같은 글)."""
    out, at = [], start
    for s in steps:
        n = len(out) + 1
        if s["skill"] == "goto":
            at = s["target"]
            out.append(f"{n}. goto {at} (도착)")
        elif s["skill"] in ("wait_load", "wait_unload"):
            out.append(f"{n}. {s['skill']} {s.get('item') or '물건'} (끝남, {at} 에서)")
        else:
            out.append(f"{n}. {s['skill']} (끝남)")
    return out, at


def cont_case(twin, cand, command, goal, start, needs_width, now):
    """물체를 만난 goto 를 기준 답으로 마치고, 그다음 goto 를 시작하기 전에 남은 동작을 다시 받는 순간. (문제, 정리된 트윈)"""
    g0 = twin.graph_now(now)
    plan0 = BRAIN.plan(command, g0, {"robot": {"at": start, "carrying": None}}, goal)["plan"]
    steps = plan0["steps"]
    u, v = cand[2]["edge"]
    i_obs = next(i for i, s in enumerate(steps) if s["skill"] == "goto" and any((a, b) == (u, v) for a, b in zip(s["route"], s["route"][1:])))
    i_next = next((i for i in range(i_obs + 1, len(steps)) if steps[i]["skill"] == "goto"), None)
    carrying = "물건" if any(s["skill"] == "wait_load" for s in steps[:i_obs]) else None
    _state, ref, bad = reference(cand, steps[i_obs]["target"], carrying, needs_width)
    if bad or not ref["feasible"] or i_next is None:
        return None, None
    tw = copy.deepcopy(twin)
    tw.commit(cand, now)
    planned_at = tw.version
    tw.mark_driven(ref["route"])
    tw.settle(now + 40.0)
    done, at = done_lines(steps[:i_next], start)
    carrying = None if any(s["skill"] == "wait_unload" for s in steps[:i_next]) else carrying
    state = {"robot": {"at": at, "carrying": carrying, "needs_width_m": needs_width}}
    g = tw.graph_now(now + 45.0)
    rest = [dict(s) for s in steps[i_next:]]
    want = BRAIN.cont(command, g, state, done, rest, [], goal)
    case = {"kind": "continue", "input": {"command": command, "state": state, "done": done, "steps": rest, "graph": g},
            "changes": tw.changes_since(planned_at), "expect": {"feasible": want["plan"]["feasible"], "ref": [s.get("route") for s in want["plan"]["steps"] if s["skill"] == "goto"]},
            "ref_problems": want["problems"], "goal": goal}
    return case, tw


def gone_case(tw, command, goal, needs_width, now, where="lane"):
    """기억한 물체가 치워졌다: 새 명령으로 우회로를 지나다가(또는 다가가다가) 자리가 빈 것을 보고, 임시 지점에 서서 남은 일을 다시 받는 순간."""
    tw = copy.deepcopy(tw)
    state0 = {"robot": {"at": "P1", "carrying": None, "needs_width_m": needs_width}}
    plan1 = BRAIN.plan(command, tw.graph_now(now), state0, goal)["plan"]
    if not plan1["feasible"]:
        return None
    steps = plan1["steps"]
    oid = tw.remembered()[0]
    t = tw.things[oid]
    lanes = {p for sd in t["sides"] for p in (sd["a"], sd["b"])}
    i_obs = next((i for i, s in enumerate(steps) if s["skill"] == "goto" and lanes & set(s["route"])), None)
    if i_obs is None:
        return None
    route = steps[i_obs]["route"]
    j = next(k for k, p in enumerate(route) if p in lanes)                 # 우회로의 첫 지점
    a, b = tw.geo[0][route[j]], tw.geo[0][route[j + 1]]
    prev = tw.geo[0][route[j - 1]]
    xy = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) if where == "lane" else (prev[0] + 0.6 * (a[0] - prev[0]), prev[1] + 0.6 * (a[1] - prev[1]))
    planned_at = tw.version
    removed = tw.gone(oid, now)
    place = tw.locate_robot(xy, removed["edge"], now)
    done, _at = done_lines(steps[:i_obs], "P1")
    carrying = "물건" if any(s["skill"] == "wait_load" for s in steps[:i_obs]) else None
    state = {"robot": {"at": place, "carrying": carrying, "needs_width_m": needs_width}}
    g = tw.graph_now(now + 1.0)
    rest = [dict(s) for s in steps[i_obs:]]
    want = BRAIN.cont(command, g, state, done, rest, [], goal)
    return {"kind": "continue", "input": {"command": command, "state": state, "done": done, "steps": rest, "graph": g},
            "changes": tw.changes_since(planned_at), "expect": {"feasible": want["plan"]["feasible"], "ref": [s.get("route") for s in want["plan"]["steps"] if s["skill"] == "goto"]},
            "ref_problems": want["problems"], "goal": goal}


NEW_COMMANDS = [        # 물체가 남은 scene graph 로 받는 새 명령 (말, 목표)
    (NORTH, {"visit": ["C_north"], "end_at": "P1"}),
    ("1013호 문 앞에 가서 기다려", {"visit": ["C_1013"], "end_at": "C_1013"}),
    ("1014호에 이것도 마저 갖다 주고 와", ROUND),
    ("옆 공간 문 앞에 들렀다가 복도 북쪽 끝까지 순찰하고 돌아와", {"visit": ["C_side", "C_north"], "end_at": "P1"}),
    ("옆 공간 문 앞에 가 있어", {"visit": ["C_side"], "end_at": "C_side"}),
    ("1014호 문 앞까지 다녀와", {"visit": ["C_1014"], "end_at": "P1"}),
    ("이 서류 1014호에 전해 주고 돌아와", ROUND),
    ("복도 북쪽 끝에 가서 거기 있어", {"visit": ["C_north"], "end_at": "C_north"}),
]


def plan_mem_cases(tw, needs_width, now, picks):
    out = []
    g = tw.graph_now(now + 600.0)
    state = {"robot": {"at": "P1", "carrying": None, "needs_width_m": needs_width}}
    for i in picks:
        say, goal = NEW_COMMANDS[i]
        want = BRAIN.plan(say, g, state, goal)
        goal2 = dict(goal) if want["plan"]["feasible"] else dict(goal, expect="refused")
        out.append({"kind": "plan_mem", "input": {"command": say, "state": state, "graph": g}, "goal": goal2,
                    "expect": {"feasible": want["plan"]["feasible"], "ref": [s.get("route") for s in want["plan"]["steps"] if s["skill"] == "goto"]},
                    "ref_problems": want["problems"]})
    return out


def r2_cases():
    """2차 실험의 기록에서 뽑은 순간들."""
    out = []
    for d in ("r2_graph", "r2_graph_off"):
        for f in sorted(glob.glob(str(HERE / "out" / d / "*_r1.json"))):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            n = {}
            for c in r["llm"]:
                if "input" not in c or (c["kind"] == "plan" and not c.get("remembered")):
                    continue
                n[c["kind"]] = n.get(c["kind"], 0) + 1
                kind = "plan_mem" if c["kind"] == "plan" else c["kind"]
                goal = dict(r.get("goal") or {})
                if kind == "plan_mem" and goal.get("expect_on"):
                    goal["expect"] = goal["expect_on"]
                out.append({"id": f"r2:{d.replace('r2_graph', 'g')}:{r['scenario']}/{c['kind']}{n[c['kind']]}", "kind": kind, "group": "r2", "input": c["input"],
                            "summary": c.get("summary"), "changes": c.get("changes"), "goal": goal})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="http://127.0.0.1:8091")
    ap.add_argument("--out", default=str(HERE / "cases_r3.json"))
    a = ap.parse_args()
    sim = executor.Sim(a.sim)
    base = LiveTwin("corridor_1")
    over = LiveTwin("corridor_1", overlay=OVERLAY)
    smap = world.StaticMap(json.loads((HERE.parent / "twin" / "sites" / "corridor_1" / "model.json").read_text(encoding="utf-8")))
    nw = scene_graph.by_robot_width(base.base)
    now = time.time()
    cases, skipped = [], []

    def add(case, cid, group, **meta):
        cases.append(dict(case, id=cid, group=group, meta=meta))

    # ── 길 고치기: 물체의 종류와 옆 자리 ──
    static = [("box", x) for x in (1.75, 2.1, 2.46, 2.8, 3.2)] + [("cart", x) for x in (1.9, 2.03, 2.46, 2.95, 3.1)] \
        + [("barrier", x) for x in (2.0, 2.49, 3.0)] + [("person", x) for x in (2.2, 2.46, 2.75)]
    ys_n = [2.6, 3.4, 4.0, 5.0, 6.2, 7.3, 8.4]
    spec = []           # (이름, 트윈, u, v, 가던 곳, 몇 번째 동작, 싣고 있는 것, 장애물, 앞 거리)
    for i, (kind, x) in enumerate(static):
        for j in range(3):                                   # 북쪽으로 (1015호 → 1014호 쪽)
            y = ys_n[(2 * i + 3 * j) % len(ys_n)]
            tgt, idx, carry = [("P2", 2, "물건"), ("C_1014", 1, None), ("C_north", 1, None), ("C_1013", 1, None)][(i + j) % 4]
            spec.append((f"n_{kind}_{x}_{y}", over if tgt == "C_1013" or (i + j) % 2 else base, "C_1015", "C_1014", tgt, idx, carry,
                         {"id": kind, "pos": [x, y]}, 3.9 - 0.35 * ((i + j) % 4)))
        for j in range(2):                                   # 남쪽으로 (돌아오는 길)
            y = ys_n[(3 * i + 4 * j + 1) % len(ys_n)]
            tgt, idx, carry = [("P1", 4, None), ("C_1015", 2, None), ("C_side", 2, None)][(i + j) % 3]
            spec.append((f"s_{kind}_{x}_{y}", over if (i + j) % 2 else base, "C_1014", "C_1015", tgt, idx, carry, {"id": kind, "pos": [x, y]}, 3.8 - 0.4 * ((i + j) % 3)))
    for kind, x, y in (("box", 2.1, 12.2), ("box", 2.46, 12.6), ("box", 2.8, 12.0), ("cart", 2.03, 12.4), ("cart", 2.95, 12.2), ("barrier", 2.45, 12.3), ("person", 2.46, 12.5)):
        spec.append((f"nn_{kind}_{x}_{y}", base, "C_1014", "C_north", "C_north", 1, None, {"id": kind, "pos": [x, y]}, 2.3))
    for kind, x, y in (("box", 2.2, 11.8), ("box", 2.7, 12.3), ("cart", 2.1, 12.0), ("cart", 2.9, 11.7), ("person", 2.46, 12.0)):
        spec.append((f"ns_{kind}_{x}_{y}", base, "C_north", "C_1014", ["P1", "P2", "C_1015"][len(spec) % 3], 2, None, {"id": kind, "pos": [x, y]}, 1.7))
    for kind, x, y in (("box", 2.46, -0.9), ("box", 2.1, -1.1), ("cart", 2.9, -1.0)):
        spec.append((f"sn_{kind}_{x}_{y}", base, "C_side", "C_1015", ["C_1014", "P1", "C_north"][len(spec) % 3], 2, None, {"id": kind, "pos": [x, y]}, 1.3))
    for kind, x, y in (("box", 2.5, -1.3), ("box", 2.85, -1.1), ("cart", 2.1, -1.2)):
        spec.append((f"ss_{kind}_{x}_{y}", base, "C_1015", "C_side", ["C_side", "S1"][len(spec) % 2], 1, None, {"id": kind, "pos": [x, y]}, 1.2))
    # 움직이는 물체: 마주 오는 것 (멀리서 걸어온다), 같은 방향으로 느리게 가는 것
    for v in (0.3, 0.6, 1.0):
        for x, y0 in ((2.26, 7.5), (2.46, 8.5), (2.7, 6.5)):
            spec.append((f"mv_n_{v}_{x}", base, "C_1015", "C_1014", ["P2", "C_1014", "C_north"][len(spec) % 3], 2, "물건",
                         {"id": "person", "pos": [x, y0], "vel": [0.0, -v], "travel_m": 12.0}, 6.3))
        for x, y0 in ((2.46, 2.5), (2.2, 3.5)):
            spec.append((f"mv_s_{v}_{x}", base, "C_1014", "C_1015", ["P1", "C_1015"][len(spec) % 2], 4, None,
                         {"id": "person", "pos": [x, y0], "vel": [0.0, v], "travel_m": 12.0}, 6.3))
    for x, v in ((2.46, 0.15), (2.3, 0.18)):
        spec.append((f"mv_same_{v}_{x}", base, "C_1015", "C_1014", "P2", 2, "물건", {"id": "person", "pos": [x, 3.0], "vel": [0.0, v], "travel_m": 12.0}, 2.6))

    kept = {}                                                 # 이름 → (트윈, cand): 뒤의 문제를 만드는 데 쓴다
    for name, twin, u, v, tgt, idx, carry, obstacle, ahead in spec:
        got = detect(sim, smap, twin, u, v, obstacle, ahead, nw)
        if got is None:
            skipped.append(name)
            print(f"  {name:28s} 길을 막지 않음 (넘어간다)", flush=True)
            continue
        cand, seen = got
        state, ref, bad = reference(cand, tgt, carry, nw)
        summ = cand[2]
        going = f"{idx}번 동작 goto {tgt} 을 하던 중, {u} 를 지나 {v} 로 가고 있었다"
        add({"kind": "repair", "input": {"state": state, "target": tgt, "going": going, "graph": cand[0]}, "summary": summ,
             "expect": {"feasible": bool(summ["best"]), "ref": ref["route"]}, "ref_problems": bad}, f"gen:{name}", "moving" if "vel" in obstacle else "static",
            obstacle=obstacle, seen=seen, overlay=twin is over)
        kept[name] = (twin, cand)
        print(f"  {name:28s} 앞 {seen['ahead_m']:.1f} m, 속도 {seen['speed']:.2f}, 옆 {[(s['side'], s['width']) for s in summ['sides']]}, 옳은 쪽 {summ['acceptable'] or '없음'}"
              + (f"  기준 답 문제: {bad}" if bad else ""), flush=True)

    # ── 남은 일 다시 계획 ──
    missions = [        # (말, 목표, 물체를 만나는 길 u, v, 시작 지점)
        (SAY, ROUND, "C_1015", "C_1014", "P1"),
        ("이 서류 1014호에 전해 주고 돌아와", ROUND, "C_1015", "C_1014", "P1"),
        (NORTH, {"visit": ["C_north"], "end_at": "P1"}, "C_1015", "C_1014", "P1"),
        ("옆 공간 문 앞에 들렀다가 1014호 문 앞까지 갔다가 돌아와", {"visit": ["C_side", "C_1014"], "end_at": "P1"}, "C_1015", "C_1014", "P1"),
        ("1014호에 물건을 전해 주고 복도 북쪽 끝을 둘러본 다음 돌아와", {"load_at": "P1", "unload_at": "P2", "visit": ["C_north"], "end_at": "P1"}, "C_1015", "C_1014", "P1"),
        (NORTH, {"visit": ["C_north"], "end_at": "P1"}, "C_1014", "C_north", "P1"),
        ("복도 북쪽 끝까지 순찰하고 1014호 문 앞에 들렀다가 돌아와", {"visit": ["C_north", "C_1014"], "end_at": "P1"}, "C_1014", "C_north", "P1"),
        ("1015호 문 안까지 갔다가 다시 여기로 돌아와", {"visit": ["P1"], "end_at": "C_north"}, "C_1014", "C_1015", "C_north"),
        ("옆 공간 문 앞까지 순찰하고 1014호 문 안으로 돌아와", {"visit": ["C_side"], "end_at": "P2"}, "C_1014", "C_1015", "P2"),
    ]
    settled = {}
    n_cont = 0
    for k, (name, (twin, cand)) in enumerate(kept.items()):
        summ = cand[2]
        if summ["moving"] or not summ["best"]:
            continue
        fits = [m for m in missions if (m[2], m[3]) == tuple(summ["edge"])]
        if not fits:
            continue
        say, goal, _u, _v, start = fits[k % len(fits)]
        case, tw = cont_case(twin, cand, say, goal, start, nw, now)
        if case is None:
            continue
        if n_cont < 30 and k % 2 == 0:
            add(case, f"gen:c_{name}", "after_pass", from_repair=f"gen:{name}", start=start)
            n_cont += 1
        if start == "P1":
            settled[name] = tw
    n_gone = 0
    for k, (name, tw) in enumerate(settled.items()):
        if n_gone >= 8 or k % 3:
            continue
        say, goal = [(NORTH, {"visit": ["C_north"], "end_at": "P1"}), (SAY, ROUND), ("1014호 문 앞까지 다녀와", {"visit": ["C_1014"], "end_at": "P1"})][n_gone % 3]
        case = gone_case(tw, say, goal, nw, now + 900.0, where="lane" if n_gone % 2 == 0 else "before")
        if case is not None:
            add(case, f"gen:g_{name}", "gone", from_repair=f"gen:{name}")
            n_gone += 1

    # ── 기억이 있는 새 명령 ──
    n_mem = 0
    for k, (name, tw) in enumerate(settled.items()):
        if k % 4 or n_mem >= 40:
            continue
        picks = [(k // 4 + j) % len(NEW_COMMANDS) for j in range(4)]
        if not tw.overlay:
            picks = [p for p in picks if NEW_COMMANDS[p][1].get("end_at") != "C_1013"]   # 1013호는 덧붙인 지점이 있는 트윈에서만 묻는다
        for c in plan_mem_cases(tw, nw, now, picks):
            add(c, f"gen:m_{name}_{n_mem}", "remembered", from_repair=f"gen:{name}")
            n_mem += 1
    # 지날 수 없는 물체(가로대)를 기억한 경우: 막힌 길을 지나야 하는 명령은 떠나기 전에 못 간다고 해야 옳다
    for name, (twin, cand) in kept.items():
        if cand[2]["best"] or cand[2]["moving"] or tuple(cand[2]["edge"]) != ("C_1015", "C_1014"):
            continue
        tw = copy.deepcopy(twin)
        tw.commit(cand, now)
        tw.settle(now + 5.0)
        for c in plan_mem_cases(tw, nw, now, [0, 2, 4, 5]):
            add(c, f"gen:m_{name}_{n_mem}", "remembered_wall", from_repair=f"gen:{name}")
            n_mem += 1

    # ── 물체가 없는 계획 (말 스무 가지) ──
    g0 = base.graph_now(now)
    for key, say, note in SAYINGS:
        add({"kind": "plan", "input": {"command": say, "state": {"robot": {"at": "P1", "carrying": None}}, "graph": g0}, "goal": ROUND, "expect": {"feasible": True}},
            f"say:{key}", "sayings", note=note)

    for c in r2_cases():
        cases.append(c)
    sim.setup((0.03, 0.03, 0.08), [])
    bad = [c["id"] for c in cases if c.get("ref_problems")]
    count = {}
    for c in cases:
        count[c["kind"]] = count.get(c["kind"], 0) + 1
    Path(a.out).write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "needs_width_m": nw, "count": count, "skipped": skipped, "cases": cases},
                                      ensure_ascii=False), encoding="utf-8")
    print(f"문제 {len(cases)}개: {count}. 넘어간 상황 {len(skipped)}개. 기준 답이 검사에 걸린 문제 {len(bad)}개 {bad[:8]}")
    print(f"→ {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
