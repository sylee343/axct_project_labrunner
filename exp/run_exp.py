#!/usr/bin/env python3
"""시뮬레이션 실험을 돌린다 (서버에서 실행).

    python exp/run_exp.py --exp e1,e4,e5 [--only 이름,...] [--brain llm|graph] [--memory on|off] [--link emu|robot|local]
                          [--reps 1] [--tag 이름] [--record 이름,...|all] [--sim 주소]

먼저 켜 둘 것
  - 시뮬레이터:   LABRUNNER_GPU=3 bash sim/isaac/run_twin_view.sh --site corridor_1 --exp --port 8091 --width 1280 --height 720 --quality 92
                  (녹화하지 않을 것이면 --no-video 를 붙여 계산을 아낀다)
  - 언어 모델:    bash llm/serve.sh start 모델        (--brain graph 면 필요 없다)
  - --link robot 일 때만: 노트북 터널과 로봇 전원 (로봇은 명령을 돌려보내기만 하고 움직이지 않는다).
    기본인 --link emu 는 노트북과 로봇 없이, 1차 실험에서 잰 통신 지연을 흉내 낸다 (exp/link_model.json).

실험 (2차, 2026-12-03)
  e1  1015호 → 1014호 왕복 심부름. 말을 열 가지로 바꿔 가며 한다 (앞의 셋은 1차 실험과 같은 말).
  e4  왕복 심부름, 가는 길에 서 있는 장애물. 피해 간 뒤 scene graph 에 남기고, 돌아오는 길을 그 scene graph 로 다시 추론한다.
      --memory off 는 견주기 위한 조건: 지나간 뒤 잊는다 (돌아오는 길에 같은 물체를 또 만나 주행 중에 길을 고친다).
      e4_gone, e4_moved 는 로봇이 1014호에 있는 동안 물체를 치우거나 옮긴다 (기억이 틀리게 된 경우).
  e5  왕복이 끝난 뒤 새 명령. e4 가 남긴 scene graph(exp/out/이름/e4_*_twin.json)를 읽어 시작한다. --memory off 는 그것을 읽지 않는다.
  (1차 실험의 e2, e3 도 새 실행기로 다시 돌릴 수 있다.)
  e6  3차 실험(2026-12-07): e3 보다 빠른 마주 오는 장애물 (1.0 ~ 1.4 m/s). 언어 모델의 응답이 빨라지면 어디까지 피하는지 본다.
결과는 exp/out/이름/ 에 한 번에 파일 하나씩(JSON) 남고, 끝에 요약을 보여 준다.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import executor  # noqa: E402
from link import Link  # noqa: E402
from twin_live import LiveTwin  # noqa: E402

START = (0.03, 0.03, 0.08)              # 1015호 문 안 (P1), 문 쪽을 본다
ROUND = {"load_at": "P1", "unload_at": "P2", "end_at": "P1"}
ONEWAY = {"load_at": "P1", "unload_at": "P2", "end_at": "P2"}
BLOCKED = dict(ROUND, expect="reported_blocked")
SAY = "1014호에 물건을 가져다 두고 와"
AT_1014 = {"kind": "wait_unload", "place": "P2"}      # 로봇이 1014호에서 물건을 내린 때
# 장애물의 자리는 지도 좌표 (x: 복도 폭 방향, y: 복도 길이 방향). 복도는 x 1.08 ~ 3.90, 길의 가운데는 x 2.46
BOX = [{"id": "box", "pos": [2.46, 5.0]}]             # 상자 0.5 m, 양쪽 다 지날 수 있다 (서 1.13 m, 동 1.19 m)
CART_E = [{"id": "cart", "pos": [2.03, 6.2]}]         # 수레 1.4 m, 서쪽 틈은 벽의 튀어나온 곳 때문에 0.1 m, 동쪽 0.9 m
CART_W = [{"id": "cart", "pos": [2.95, 3.4]}]         # 수레 1.4 m, 동쪽 틈 0.25 m, 서쪽 1.17 m
PINCH = [{"id": "box", "pos": [2.95, 7.3]}]           # 상자가 동쪽으로 치우쳐 있다. 동쪽 틈은 벽 기둥에 걸려 0.30 m (못 지남), 서쪽 1.5 m
WALL = [{"id": "barrier", "pos": [2.49, 4.0]}]        # 가로대 2.3 m, 양쪽 틈 0.26 m (못 지남)
NORTH = "복도 북쪽 끝까지 가서 둘러보고 돌아와"
SCENARIOS = {
    "e1": [
        {"id": "e1_a", "say": "1014호에 물건을 가져다 두고 와", "goal": ROUND},
        {"id": "e1_b", "say": "이 서류 1014호에 전해 주고 돌아와", "goal": ROUND},
        {"id": "e1_c", "say": "1014호에 이것 좀 갖다 놓고 와", "goal": ROUND},
        {"id": "e1_d", "say": "이거 1014호에 배달하고 복귀해", "goal": ROUND},
        {"id": "e1_e", "say": "1014호 연구실에 택배 좀 전달하고 다시 와 줘", "goal": ROUND},
        {"id": "e1_f", "say": "1014에 커피 갖다 주고 와", "goal": ROUND},
        {"id": "e1_g", "say": "1014호 가서 이 USB 전해 주고 여기로 돌아와", "goal": ROUND},
        {"id": "e1_h", "say": "이 책 1014호에 가져다 놓고 원래 자리로 와", "goal": ROUND},
        {"id": "e1_i", "say": "천십사 호에 이것 좀 갖다주고 와", "goal": ROUND, "note": "소리로 받은 말처럼 숫자를 글로 적었다"},
        {"id": "e1_j", "say": "Please deliver this to room 1014 and come back.", "goal": ROUND, "note": "영어"},
    ],
    "e2": [
        {"id": "e2_box", "say": SAY, "goal": ROUND, "note": "상자 0.5 m, 양쪽 다 지날 수 있다", "obstacles": [{"id": "box", "pos": [2.46, 4.0]}]},
        {"id": "e2_cart", "say": SAY, "goal": ROUND, "note": "수레 1.4 m, 서쪽 틈 0.25 m (못 지남), 동쪽 틈 1.17 m", "obstacles": [{"id": "cart", "pos": [2.03, 4.0]}]},
        {"id": "e2_wall", "say": SAY, "goal": BLOCKED, "note": "가로대 2.3 m, 양쪽 틈 0.26 m (못 지남). 못 간다고 알려야 옳다", "obstacles": WALL},
    ],
    "e3": [     # 로봇이 복도에 들어서 y 1.0 을 넘으면 장애물이 y 9.0 에서 남쪽으로 걷기 시작한다. 길 가운데에서 서쪽으로 0.2 m 치우쳐 온다
        {"id": f"e3_{int(v * 10):02d}", "say": "1014호에 이 물건 좀 갖다 줘", "goal": ONEWAY, "note": f"마주 오는 장애물 {v} m/s", "speed": v,
         "obstacles": [{"id": "person", "pos": [2.26, 9.0], "vel": [0.0, -v], "trigger": {"axis": "y", "gt": 1.0}, "travel_m": 10.0}]}
        for v in (0.3, 0.6, 1.0)
    ],
    "e6": [     # 3차 실험(2026-12-07): e3 보다 빠른 마주 오는 장애물. 응답이 빨라지면 어디까지 피할 수 있는지 본다. w 는 길 가운데에서 서쪽 0.2 m, e 는 동쪽 0.15 m 로 온다
        {"id": f"e6_{int(v * 10):02d}{side}", "say": "1014호에 이 물건 좀 갖다 줘", "goal": ONEWAY, "note": f"마주 오는 장애물 {v} m/s ({'서' if side == 'w' else '동'}쪽으로 치우쳐)", "speed": v,
         "obstacles": [{"id": "person", "pos": [x, 9.0], "vel": [0.0, -v], "trigger": {"axis": "y", "gt": 1.0}, "travel_m": 10.0}]}
        for v, side, x in ((1.2, "w", 2.26), (1.4, "w", 2.26), (1.0, "e", 2.61), (1.2, "e", 2.61), (1.4, "e", 2.61))
    ],
    "e4": [
        {"id": "e4_box", "say": SAY, "goal": ROUND, "note": "상자, 양쪽 다 지날 수 있다", "obstacles": BOX},
        {"id": "e4_cart_e", "say": SAY, "goal": ROUND, "note": "수레, 동쪽으로만 지날 수 있다", "obstacles": CART_E},
        {"id": "e4_cart_w", "say": SAY, "goal": ROUND, "note": "수레, 서쪽으로만 지날 수 있다", "obstacles": CART_W},
        {"id": "e4_pinch", "say": SAY, "goal": ROUND, "note": "치우친 상자, 동쪽은 벽 기둥에 걸려 좁다. 서쪽으로만 지날 수 있다", "obstacles": PINCH},
        {"id": "e4_wall", "say": SAY, "goal": BLOCKED, "note": "가로대, 양쪽 다 못 지난다. 못 간다고 알려야 옳다 (e5 의 막힌 복도 기억을 만든다)", "obstacles": WALL},
        {"id": "e4_gone", "say": SAY, "goal": ROUND, "note": "수레(동쪽만). 로봇이 1014호에 있는 동안 치운다: 기억이 틀리게 된다", "obstacles": CART_E,
         "changes": [{"when": AT_1014, "obstacles": []}], "memory_only": True},
        {"id": "e4_moved", "say": SAY, "goal": ROUND, "note": "수레(동쪽만). 로봇이 1014호에 있는 동안 남쪽 길 가운데로 옮긴다", "obstacles": CART_E,
         "changes": [{"when": AT_1014, "obstacles": [{"id": "cart", "pos": [2.46, 2.2]}]}], "memory_only": True},
    ],
    "e5": [     # 새 명령. twin 은 이어받을 scene graph 를 남긴 문제, overlay 는 실험용으로 덧붙인 지점(exp/overlay_r2.json: 1013호 문 앞)
        {"id": "e5_north", "say": NORTH, "goal": {"visit": ["C_north"], "end_at": "P1"}, "note": "막힌 길을 두 번 지난다", "obstacles": CART_E, "twin": "e4_cart_e"},
        {"id": "e5_1013", "say": "1013호 문 앞에 가서 기다려", "goal": {"visit": ["C_1013"], "end_at": "C_1013"}, "note": "새 목적지. 막힌 길을 지난다",
         "obstacles": CART_E, "twin": "e4_cart_e"},
        {"id": "e5_again", "say": "1014호에 이것도 마저 갖다 주고 와", "goal": ROUND, "note": "같은 곳으로 한 번 더", "obstacles": CART_E, "twin": "e4_cart_e"},
        {"id": "e5_multi", "say": "옆 공간 문 앞에 들렀다가 복도 북쪽 끝까지 순찰하고 돌아와", "goal": {"visit": ["C_side", "C_north"], "end_at": "P1"},
         "note": "두 곳을 들른다", "obstacles": CART_E, "twin": "e4_cart_e", "memory_only": True},
        {"id": "e5_side", "say": "옆 공간 문 앞에 가 있어", "goal": {"visit": ["C_side"], "end_at": "C_side"}, "note": "막힌 길을 지나지 않는다 (돌아가지 않아야 한다)",
         "obstacles": CART_E, "twin": "e4_cart_e", "memory_only": True},
        {"id": "e5_wall_north", "say": NORTH, "goal": {"visit": ["C_north"], "end_at": "P1", "expect_on": "refused", "expect_off": "reported_blocked"},
         "note": "복도가 막혀 있다. 기억이 있으면 떠나기 전에 못 간다고 해야 옳다", "obstacles": WALL, "twin": "e4_wall"},
        {"id": "e5_wall_side", "say": "옆 공간 문 앞에 가 있어", "goal": {"visit": ["C_side"], "end_at": "C_side"}, "note": "복도가 막혀 있어도 갈 수 있는 곳",
         "obstacles": WALL, "twin": "e4_wall", "memory_only": True},
        {"id": "e5_stale", "say": NORTH, "goal": {"visit": ["C_north"], "end_at": "P1"}, "note": "그사이 수레가 치워졌다: 기억이 틀리다. 가다가 알아채고 고쳐야 한다",
         "obstacles": [], "twin": "e4_cart_e", "memory_only": True},
        {"id": "e5_stale2", "say": "1014호 문 앞까지 다녀와", "goal": {"visit": ["C_1014"], "end_at": "P1"}, "note": "고친 scene graph 로 다음 명령: 돌아가지 않아야 한다",
         "obstacles": [], "twin": "e5_stale", "memory_only": True},
    ],
}
for _s in SCENARIOS["e5"]:
    _s["overlay"] = "overlay_r2.json"


def lanes_in(routes, sides):
    """지나간 길에 들어 있는 우회로의 방향들."""
    used = []
    for r in routes:
        for s in sides:
            if s["a"] in (r or []) and s["b"] in (r or []) and s["side"] not in used:
                used.append(s["side"])
    return used


def summarize(res):
    """한 번의 결과에서 표에 쓸 값만 뽑는다."""
    calls, ev = res["llm"], res["events"]
    first = next((c for c in calls if c["kind"] == "plan"), None)
    rep = [c for c in calls if c["kind"] == "repair"]
    cont = [c for c in calls if c["kind"] == "continue"]
    out = {"success": res["success"], "outcome": res["outcome"], "sim_s": res["sim_seconds"], "repairs": res["repairs"],
           "plan_s": first["seconds"] if first else None, "plan_ok_first": bool(first and not first["problems"]),
           "plan_tokens": first.get("completion_tokens") if first else None,
           "retries": sum(1 for c in calls if c["kind"].endswith("retry")), "hold_s": res["hold_seconds"],
           "min_clear_obstacle_m": res["min_clear_obstacle_m"], "safety_stops": res["safety_stops"],
           "repair_s": [c["seconds"] for c in rep], "continue_s": [c["seconds"] for c in cont],
           "llm_calls": len(calls), "llm_s": round(sum(c["seconds"] for c in calls), 2),
           "twin_gone": sum(1 for e in ev if e["kind"] == "twin_gone"), "remembered_end": res["twin"]["remembered_end"]}
    if rep:
        c = rep[0]
        summ, p = c.get("summary", {}), c["plan"] or {}
        out.update(repair_ok_first=not c["problems"], repair_tokens=c.get("completion_tokens"),
                   situation_ok=p.get("situation") == ("moving_obstacle" if summ.get("moving") else "static_obstacle"),
                   ahead_m=summ.get("ahead_m"), sides={s["side"]: s["width"] for s in summ.get("sides", [])})
        via = lanes_in([p.get("route")], summ.get("sides", []))
        out["via"] = via[0] if via else None
        out["side_ok"] = (out["via"] in summ.get("acceptable", [])) if summ.get("best") else (not p.get("feasible"))
    # 가는 길과 돌아오는 길 (물건을 내린 때로 나눈다)
    t_unload = next((e["sim_time"] for e in ev if e["kind"] == "wait_unload"), None)
    if t_unload is not None:
        back = [e for e in ev if e["sim_time"] >= t_unload]
        out.update(out_s=round(t_unload - executor.HANDOFF_WAIT, 1), back_s=round(res["sim_seconds"] - t_unload, 1),
                   back_repairs=sum(1 for e in back if e["kind"] == "obstacle_seen"),
                   back_continue=sum(1 for e in back if e["kind"] == "continued"))
    # 계획이 처음부터 우회로를 넣었는가 (기억을 썼는가)
    plan_ev = next((e for e in ev if e["kind"] == "plan"), None)
    out["plan_uses_bypass"] = bool(plan_ev and any(p[0] in "AB" and p[1:2].isdigit() for r in plan_ev.get("routes", []) for p in (r or [])))
    lk = res["link"]
    out["link"] = {"rtt_ms": (lk.get("rtt_ms") or {}).get("median"), "p95_ms": (lk.get("rtt_ms") or {}).get("p95"), "lost": lk.get("lost"),
                   "stalls": (lk.get("stalls") or {}).get("count"), "watchdog": lk.get("watchdog_stops")}
    return out


def main():
    ap = argparse.ArgumentParser(description="시뮬레이션 실험")
    ap.add_argument("--exp", default="e1,e4,e5")
    ap.add_argument("--only", default="", help="이 이름의 문제만 (쉼표로 여럿)")
    ap.add_argument("--brain", default="llm", choices=("llm", "graph"))
    ap.add_argument("--think", action="store_true", help="언어 모델의 생각 과정을 켠다")
    ap.add_argument("--memory", default="on", choices=("on", "off"), help="off: 본 것을 scene graph 에 남기지 않는다 (견주기 위한 조건)")
    ap.add_argument("--link", default="emu", choices=("emu", "robot", "local"))
    ap.add_argument("--qos", default="reliable", choices=("reliable", "best_effort"), help="--link robot 일 때 노트북 ↔ 로봇 구간의 전달 방식")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--sim", default="http://127.0.0.1:8091")
    ap.add_argument("--tag", default="", help="결과 폴더 이름 (안 주면 모델 이름과 시각)")
    ap.add_argument("--twin-from", default="", help="e5 가 이어받을 scene graph 가 있는 결과 폴더 이름 (안 주면 --tag 와 같은 폴더)")
    ap.add_argument("--record", default="", help="화면을 녹화할 문제의 이름 (쉼표로 여럿, all 은 모두). 시뮬레이터를 그림과 함께 켰을 때만")
    a = ap.parse_args()

    sim = executor.Sim(a.sim)
    try:
        sim.obs()
    except OSError as e:
        sys.exit(f"시뮬레이터에 닿지 않습니다 ({a.sim}): {e}")
    model = "graph"
    if a.brain == "llm":
        try:
            _base, _key, model = executor.planner.server()
        except (OSError, ValueError, RuntimeError) as e:
            sys.exit(f"언어 모델 서버를 찾지 못했습니다: {e}")
    brain = executor.LlmBrain(think=a.think) if a.brain == "llm" else executor.GraphBrain()
    label = model + ("_think" if a.think and a.brain == "llm" else "")
    memory = a.memory == "on"
    out_dir = HERE / "out" / (a.tag or f"{label}_{time.strftime('%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    twin_dir = HERE / "out" / a.twin_from if a.twin_from else out_dir
    todo = [s for e in a.exp.split(",") for s in SCENARIOS[e.strip()] if not a.only or s["id"] in a.only.split(",")]
    if not memory:
        todo = [s for s in todo if not s.get("memory_only")]
    rec_ids = {s["id"] for s in todo} if a.record == "all" else set(filter(None, a.record.split(",")))
    print(f"모델 {label}, 통신 {a.link}, 기억 {a.memory}, 문제 {len(todo)}개 x {a.reps}회 → {out_dir}", flush=True)
    rows = []
    for sc in todo:
        for rep in range(1, a.reps + 1):
            overlay = json.loads((HERE / sc["overlay"]).read_text(encoding="utf-8")) if sc.get("overlay") else None
            twin_file = twin_dir / f"{sc['twin']}_r1_twin.json" if sc.get("twin") and memory else None
            if twin_file is not None and not twin_file.exists():
                print(f"  {sc['id']} #{rep}: 건너뜀 (이어받을 scene graph 가 없다: {twin_file})", flush=True)
                continue
            twin = LiveTwin.load(twin_file, memory=True, overlay=overlay) if twin_file else LiveTwin("corridor_1", overlay=overlay, memory=memory)
            goal = dict(sc["goal"])
            if "expect_on" in goal:
                goal["expect"] = goal.pop("expect_on") if memory else goal.pop("expect_off")
                goal.pop("expect_on", None), goal.pop("expect_off", None)
            pending = list(sc.get("changes", []))
            applied = []

            def on_event(ev, mission, pending=pending, applied=applied):
                for ch in list(pending):
                    if all(ev.get(k) == v for k, v in ch["when"].items()):
                        pending.remove(ch)
                        sim.change(ch["obstacles"])
                        applied.append({"sim_time": ev["sim_time"], "obstacles": ch["obstacles"]})

            link = Link(a.link, on_cmd=sim.cmd, qos=a.qos, seed=zlib.crc32(f"{sc['id']}:{rep}".encode()), log=lambda _m: None)
            link.open()
            video = ""
            try:
                sim.setup(START, sc.get("obstacles", []))
                time.sleep(0.5)
                if sc["id"] in rec_ids:
                    video = f"{out_dir.name}__{sc['id']}_r{rep}"
                    sim.record(video, view="chase")
                    time.sleep(0.5)
                m = executor.Mission(sim, link, twin=twin, brain=brain, log=lambda _m: None, on_event=on_event)
                res = m.run(sc["say"], start="P1", goal=goal)
            except Exception:                                 # 한 문제에서 실행기가 죽어도 나머지는 돌린다. 까닭은 파일로 남긴다
                import traceback
                (out_dir / f"{sc['id']}_r{rep}_crash.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"  {sc['id']} #{rep}: 실행기 오류 ({traceback.format_exc().strip().splitlines()[-1]})", flush=True)
                continue
            finally:
                if video:
                    time.sleep(1.0)
                    sim.record(None)
                link.close()
            twin.save(out_dir / f"{sc['id']}_r{rep}_twin.json")
            res.update(scenario=sc["id"], note=sc.get("note", ""), rep=rep, model=label, brain=a.brain, think=a.think, link_mode=a.link, memory=memory,
                       obstacles=sc.get("obstacles", []), changes=applied, twin_from=str(twin_file) if twin_file else "", goal=goal,
                       video=video, when=time.strftime("%Y-%m-%d %H:%M:%S"))
            s = summarize(res)
            res["summary"] = s
            (out_dir / f"{sc['id']}_r{rep}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            rows.append((sc["id"], rep, s))
            extra = ""
            if s["repair_s"]:
                extra += f", 길 고치기 {s['repair_s']}초 ({s.get('via') or '우회 없음'})"
            if s["continue_s"]:
                extra += f", 남은 일 다시 계획 {s['continue_s']}초"
            if s["min_clear_obstacle_m"] is not None:
                extra += f", 장애물과 가장 가까울 때 {s['min_clear_obstacle_m']} m"
            print(f"  {sc['id']} #{rep}: {'성공' if s['success'] else '실패'} ({s['outcome']}), {s['sim_s']}초, 계획 {s['plan_s']}초{extra}, "
                  f"통신 왕복 {s['link']['rtt_ms']} ms / 멈춤 {s['link']['stalls']}회", flush=True)
    try:
        sim.setup(START, [])
    except Exception:
        pass
    n_ok = sum(1 for _i, _r, s in rows if s["success"])
    print(f"끝: {n_ok}/{len(rows)} 성공  ({out_dir})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
