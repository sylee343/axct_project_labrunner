#!/usr/bin/env python3
"""말 한마디를 로봇에게 시킨다 (서버에서 실행. axct_project 의 python). 실험 묶음(run_exp.py)과 같은 실행기를 한 번 부르는 입구다.

    python exp/mission.py "1014호에 물건을 가져다 두고 와"                                  시뮬레이터 속 로봇 (기본)
    python exp/mission.py "복도 북쪽 끝까지 가서 둘러보고 돌아와" --obstacles cart@2.03,6.2 --record demo1
    python exp/mission.py "1014호에 물건을 가져다 두고 와" --robot real                     실제 로봇 (로봇이 움직인다)
    python exp/mission.py "1014호에 물건을 가져다 두고 와" --robot test                     실제 주행 프로그램을 시뮬레이터 속 로봇으로 시험
    python exp/mission.py --forget [--robot real]                                          scene graph 를 지도에서 만든 처음 상태로 되돌린다

scene graph 는 심부름 사이에 이어 쓴다: --twin 파일(기본 exp/out/live/twin.json, 실제 로봇은 twin_real.json)을 읽어 시작하고 끝나면 거기에 다시 쓴다.
먼저 본 물체는 다음 심부름의 계획에 처음부터 들어가고, 없어진 것을 보면 지워진다.
로봇의 자리도 이어진다: 심부름이 끝난 지점과 자세를 그 옆의 robot*.json (robot_real.json, robot.json)에 적어 두고, 다음 심부름은 --start 를 안 주면 거기서 시작한다.
로봇을 손으로 옮겼으면 --start 지점(과 --start-pose)으로 알려 준다. 방향을 잘못 알려 줘도 네 방향을 맞춰 보고 라이다에 가장 잘 맞는 쪽을 고른다.

--robot sim   시뮬레이터가 로봇의 몸과 라이다, 참 위치를 준다 (먼저 켜 둘 것: sim/isaac/run_twin_view.sh --exp, llm/serve.sh start).
              로봇은 --start 지점에 놓고 시작한다. --obstacles 로 물체를 놓을 수 있다 (이름@x,y. 이름은 box, cart, barrier, person).
--robot real  실제 로봇. 서버 → 노트북(exp/laptop_drive.py) → 로봇의 /cmd_vel 로 속도 명령이 가고, 라이다와 바퀴 기록이 올라온다 (exp/robot_io.py).
              위치는 라이다와 바퀴 기록으로 추정한다 (exp/localize.py). 로봇을 --start-pose 근처에 놓고 시작한다 (25 cm, 20도쯤 어긋나도 찾는다).
              싣고 내리는 것은 이 터미널에서 Enter 로 알린다. 끝내려면 Ctrl+C (0 속도를 보내고 닫는다).
--robot test  real 과 같은 프로그램을 쓰되 로봇 자리에 시뮬레이터 속 로봇을 둔다 (tests/fake_robot_sim.py 가 /lr_test/... 주제로 잇는다).
              시뮬레이터의 참 위치는 채점에만 쓴다: 끝나면 추정한 위치와의 차이를 보여 준다. 실제 로봇의 주제는 건드리지 않는다.
"""
import argparse
import builtins
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import executor  # noqa: E402
import world  # noqa: E402
from link import Link  # noqa: E402
from robot_io import RealRobot, start_candidates  # noqa: E402
from twin_live import LiveTwin  # noqa: E402

START_POSE = "0.03,0.03,4.6"            # 1015호 문 안 (P1), 문 쪽을 본다: x(m), y(m), 방향(도)
FACING = {"P1": 4.6, "P2": 180.0, "C_1015": 90.0, "C_1014": -90.0, "C_north": -90.0, "C_side": 90.0, "S1": 0.0}     # 지점에 놓을 때 보게 하는 쪽 (갈 길 쪽. 0 은 동쪽, 90 은 북쪽)
TEST_ROS = "export LABRUNNER_SIM_DOMAIN=34; source {root}/sim/ros_env.sh > /dev/null 2>&1; "


MON = {"on": False, "lock": threading.Lock()}       # --monitor: 보는 화면(web/mission_web.py)에 줄 것을 '@@' 로 시작하는 JSON 한 줄씩으로 낸다


def emit(t_, /, **data):
    """보는 화면에 한 줄을 보낸다. 받는 쪽이 사라졌으면(콘솔이 죽었다) 심부름을 멈춘다: 보는 사람 없이 로봇이 다니지 않게 한다."""
    if not MON["on"]:
        return
    try:
        with MON["lock"]:
            sys.__stdout__.write("@@" + json.dumps(dict(data, t=t_), ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
            sys.__stdout__.flush()
    except (OSError, ValueError):
        MON["on"] = False
        os.kill(os.getpid(), signal.SIGINT)


def locked_print(*a, **k):
    """--monitor 일 때의 print: 여러 스레드의 글이 한 줄 안에서 섞이지 않게 한 번에 쓴다."""
    text = k.get("sep", " ").join(str(x) for x in a) + k.get("end", "\n")
    try:
        with MON["lock"]:
            sys.__stdout__.write(text)
            sys.__stdout__.flush()
    except (OSError, ValueError):
        pass


def ask_enter(text, kind="confirm"):
    """Enter 를 기다린다. 입력이 닫혀 있으면(터미널도 콘솔도 없다) 거짓: 확인으로 치지 않는다."""
    print(text, flush=True)
    emit("ask", kind=kind, text=text.lstrip("▶ "))
    try:
        line = sys.stdin.readline()
    except (OSError, ValueError):
        line = ""
    emit("answered", kind=kind, ok=line != "")
    return line != ""


def event_text(ev, llm=()):
    """일어난 일 하나를 화면에 보일 글로 (글, 중요한가)."""
    k = ev["kind"]
    sec = lambda key="seconds": float(ev.get(key) or ev.get("waited_s") or 0.0)      # noqa: E731
    if k == "plan":
        words = [{"wait_load": "싣기", "wait_unload": "내리기"}.get(s[0]) or (s[1] if s[0] == "goto" else s[0]) for s in ev.get("steps") or []]
        t = next((c["seconds"] for c in llm if c["kind"] in ("plan", "plan_retry")), None)
        by = any(x[0] in "AB" and x[1:2].isdigit() for r in ev.get("routes") or [] for x in (r or []))
        return "계획" + (f" ({t:.1f}초)" if t is not None else "") + ": " + " → ".join(words) + (" (전에 본 물체를 피하는 우회로로)" if by else ""), True
    if k in ("wait_load", "wait_unload"):
        return f"{ev['place']} 에서 물건을 " + ("실음" if k == "wait_load" else "내림"), False
    if k == "arrived":
        return f"{ev['place']} 도착", False
    if k == "obstacle_seen":
        how = f", 초속 {ev['speed']} m 로 " + ("다가옴" if ev.get("coming") else "움직임") if (ev.get("speed") or 0) > 0.05 else ""
        return f"지도에 없는 물체 발견 (앞 {ev['ahead_m']} m{how}). scene graph 에 {ev.get('obstacle', '물체')} 와 우회로를 넣고 언어 모델에 길을 물음", True
    if k == "repaired":
        if ev.get("problems"):
            return f"길 고치기 ({sec():.1f}초): 답이 검사에 걸림 — {'; '.join(ev['problems'])[:160]}", True
        if ev.get("feasible") and ev.get("route"):
            return f"길 고침 ({sec():.1f}초): " + " → ".join(ev["route"]), True
        return f"길 고치기 ({sec():.1f}초): 지날 수 있는 길이 없다고 답함. 서서 사람에게 알림", True
    if k == "continued":
        routes = ev.get("routes") or []
        return f"scene graph 가 바뀌어 남은 일을 다시 계획 ({sec():.1f}초): " + (" → ".join(routes[0]) if routes and routes[0] else "갈 수 없음"), True
    if k == "twin_gone":
        return f"{ev['obstacle']} 자리가 비어 있음을 봄. scene graph 에서 지우고 막힌 길을 다시 엶", True
    if k == "measured":
        return ev.get("text") or f"{ev.get('obstacle')} 의 크기를 다시 잼", False
    if k in ("sighted", "sight_gone"):
        return ev.get("text") or k, False
    if k == "contact":
        return "부딪힘", True
    if k == "say":
        return f"말: {ev.get('text', '')}", False
    if k.endswith("_error"):
        return f"{k}: {ev.get('error', '')}", True
    return k, False


OUTCOME = {"done": "끝", "reported_blocked": "못 간다고 알림", "refused": "떠나지 않음 (갈 수 없다고 답함)", "link_down": "통신이나 위치 추정이 끊겨 섬",
           "llm_error": "언어 모델이 답하지 않음", "collision": "부딪힘", "timeout": "시간 한도를 넘김", "stuck": "나아가지 못함", "handoff_timeout": "싣고 내리기 확인이 오지 않음",
           "plan_invalid": "계획이 검사에 걸림", "repair_invalid": "고친 길이 검사에 걸림", "continue_invalid": "다시 세운 계획이 검사에 걸림", "route_invalid": "길의 모양을 찾지 못함"}


def monitor(m, body, sim, robot, stop, last_cmd):
    """(다른 스레드) 심부름이 도는 동안 로봇의 자리와 라이다, 언어 모델의 답, scene graph 가 바뀐 것을 보는 화면에 보낸다.
    자리는 초당 10번(트윈 화면의 로봇이 부드럽게 따라가게), 라이다는 초당 2번."""
    n_llm = n_snap = n_hist = n = 0
    cur = doing = None
    h0 = len(m.twin.history)
    while not stop.wait(0.1):
        n += 1
        try:
            if not hasattr(m, "events"):
                continue
            sc = (body.obs() or {}).get("scan")
            if sc:
                tick = {"sim_time": round(getattr(m, "sim_t", 0.0), 1), "pose": [round(float(v), 3) for v in sc["pose"]], "place": m.place, "carrying": m.carrying,
                        "cmd": [round(v, 3) for v in last_cmd], "repairs": m.repairs, "safety_stops": m.safety_stops}
                if n % 5 == 0:
                    tick["ranges_cm"] = [int(round(min(max(float(r), 0.0), 20.0) * 100)) for r in sc["ranges"]]
                if robot is not None:
                    tick["loc"] = sc.get("loc")
                    st = robot.status
                    tick["robot"] = {k: st.get(k) for k in ("battery", "scan_hz", "odom_hz", "watchdog", "relay_stops")}
                    tick["alive"], tick["why"] = robot.alive, robot.why
                    if n % 20 == 0:
                        ls = robot.stats()
                        tick["link"] = {"rtt_ms": ls.get("rtt_ms"), "lost": ls.get("lost"), "stalls": ls.get("stalls")}
                    if sim is not None and n % 5 == 0:                    # 시험: 시뮬레이터의 참 위치와 실제 물체 (견주어 보려는 것)
                        tr = sim.obs()
                        tick["truth"] = {"pose": [round(float(v), 3) for v in tr["scan"]["pose"]], "obstacles": {k: v["pos"] for k, v in (tr.get("obstacles") or {}).items()}}
                elif n % 5 == 0:
                    tick["truth"] = {"obstacles": {k: v["pos"] for k, v in (body.obs().get("obstacles") or {}).items()}}
                emit("tick", **tick)
            if m.doing is not None and m.doing is not doing:
                doing = m.doing
                emit("step", i=doing[0], steps=[[s.get("skill"), s.get("target") or s.get("item") or ""] for s in doing[1]])
            if m.cur is not None and m.cur is not cur:
                cur = m.cur
                emit("route", **cur)
            while n_llm < len(m.llm_calls):
                c = m.llm_calls[n_llm]
                n_llm += 1
                emit("llm", kind=c["kind"], seconds=c["seconds"], first=c.get("first"), problems=c.get("problems"), model=c.get("model"), format=c.get("format"),
                     prompt_tokens=c.get("prompt_tokens"), completion_tokens=c.get("completion_tokens"), sim_time=c.get("sim_time"))
            if n_snap < len(m.twin_snaps):
                n_snap = len(m.twin_snaps)
                emit("twin", **m.twin_snaps[-1])
            while h0 + n_hist < len(m.twin.history):
                h = m.twin.history[h0 + n_hist]
                n_hist += 1
                emit("twin_note", version=h.get("version"), text=h.get("text"))
        except Exception as e:                                # 보는 화면 쪽의 잘못으로 주행이 죽지 않게 한다
            emit("text", line=f"(monitor) {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description="말 한마디를 로봇에게 시킨다")
    ap.add_argument("say", nargs="?", default="")
    ap.add_argument("--robot", default="sim", choices=("sim", "real", "test"), help="sim: 시뮬레이터 속 로봇, real: 실제 로봇, test: 실제 주행 프로그램을 시뮬레이터로 시험")
    ap.add_argument("--twin", default="", help="이어 쓰는 scene graph 파일 (기본 exp/out/live/twin.json, 실제 로봇은 twin_real.json)")
    ap.add_argument("--forget", action="store_true", help="scene graph 를 처음 상태로 되돌리고 끝낸다")
    ap.add_argument("--overlay", default="", help="scene graph 에 덧붙일 것 (예: exp/overlay_r2.json. 새로 시작할 때만 쓰인다)")
    ap.add_argument("--start", default="", help="로봇이 시작하는 지점. 안 주면 지난 심부름이 끝난 자리 (없으면 P1)")
    ap.add_argument("--start-pose", default="", help="real, test: 로봇을 놓은 자리 x,y,방향(도). 안 주면 --start 지점에서 갈 길 쪽을 보게 놓았다고 본다 (0.6 m, 25도까지는 찾는다)")
    ap.add_argument("--vmax", type=float, default=0.22, help="가장 빠른 속도 (m/s). 실제 주행의 첫 시험에서는 0.12 쯤으로 낮춘다")
    ap.add_argument("--wmax", type=float, default=1.2, help="가장 빠른 회전 (rad/s). 실제 주행의 첫 시험에서는 0.8 쯤으로 낮춘다")
    ap.add_argument("--obstacles", default="", help="sim, test: 시뮬레이터에 놓을 물체. 이름@x,y 를 띄어 여럿 (예: 'cart@2.03,6.2 box@2.46,3.0')")
    ap.add_argument("--link", default="emu", choices=("emu", "local", "robot"), help="sim: 속도 명령이 지나는 길")
    ap.add_argument("--sim", default="http://127.0.0.1:8091")
    ap.add_argument("--record", default="", help="sim: 화면을 이 이름으로 녹화한다 (exp/out/video/이름.mp4)")
    ap.add_argument("--yes", action="store_true", help="real: 시작하기 전에 묻지 않는다.  test: 싣고 내리기를 2초 기다림으로 넘긴다")
    ap.add_argument("--monitor", action="store_true", help="보는 화면(web/mission_web.py)에 줄 것을 '@@' 로 시작하는 JSON 줄로도 낸다")
    a = ap.parse_args()
    if a.monitor:
        MON["on"] = True
        builtins.print = locked_print

    def on_term(*_):                                           # 끝내라는 신호(SIGTERM)도 Ctrl+C 처럼 0 속도를 보내고 닫는다
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    real = a.robot in ("real", "test")
    path = Path(a.twin) if a.twin else HERE / "out" / "live" / ("twin_real.json" if a.robot == "real" else "twin.json")
    overlay = json.loads(Path(a.overlay).read_text(encoding="utf-8")) if a.overlay else None
    where = path.with_name(path.stem.replace("twin", "robot", 1) + ".json")       # 로봇이 지난 심부름을 끝낸 자리 (twin_real.json 옆의 robot_real.json)
    if a.forget:
        LiveTwin("corridor_1", overlay=overlay).save(path)
        if a.robot != "real":                                   # 시뮬레이터 속 로봇은 처음 자리로 돌아간다 (실제 로봇은 있는 곳에 그대로 있다)
            where.write_text("null", encoding="utf-8")
        print(f"scene graph 를 처음 상태로 되돌렸습니다: {path}")
        return 0
    if not a.say:
        sys.exit(__doc__)
    twin = LiveTwin.load(path, overlay=overlay) if path.exists() else LiveTwin("corridor_1", overlay=overlay)
    try:
        last = json.loads(where.read_text(encoding="utf-8")) if where.exists() else None
    except ValueError:
        last = None
    base_places = {k: v for k, v in LiveTwin("corridor_1").geo[0].items()}       # 지도에서 만든 지점들 (우회 지점처럼 잠깐 생기는 것은 뺀다)
    resumed = False
    if not a.start:                                             # 시작하는 지점을 안 줬다: 지난 심부름이 끝난 자리에서 이어 간다
        if last and last.get("pose"):
            lx, ly = last["pose"][:2]
            near = min(base_places, key=lambda k: math.hypot(base_places[k][0] - lx, base_places[k][1] - ly))
            if last.get("place") in base_places and math.hypot(base_places[last["place"]][0] - lx, base_places[last["place"]][1] - ly) < 0.6:
                a.start, resumed = last["place"], True
            elif math.hypot(base_places[near][0] - lx, base_places[near][1] - ly) < 0.6:
                a.start, resumed = near, True
            else:
                text = (f"로봇이 지점 위에 있지 않습니다 (마지막 자리 ({lx:.2f}, {ly:.2f}), 가장 가까운 지점 {near} 에서 "
                        f"{math.hypot(base_places[near][0] - lx, base_places[near][1] - ly):.1f} m). 로봇을 지점에 옮겨 놓고 시작하는 지점(--start)을 알려 주세요.")
                print("시작하지 않습니다: " + text)
                emit("refused_start", text=text)
                return 1
        else:
            a.start = "P1"
    if a.start not in twin.geo[0]:
        sys.exit(f"scene graph 에 없는 지점입니다: {a.start}")
    executor.V_MAX = max(0.05, min(0.22, a.vmax))
    executor.W_MAX = max(0.3, min(1.2, a.wmax))
    obstacles = []
    for word in a.obstacles.split():
        name, xy = word.split("@")
        obstacles.append({"id": name, "pos": [float(v) for v in xy.split(",")]})
    x, y = twin.geo[0][a.start]
    # 처음 자리의 후보: (알려 준 자리) 또는 (지난 심부름이 끝난 자세, 지점에 놓았을 때의 기본 방향, 그리고 방향만 돌린 것들). 라이다에 가장 잘 맞는 것을 고른다
    if a.start_pose:
        sx, sy, sdeg = (float(v) for v in a.start_pose.split(","))
        cands = [(sx, sy, math.radians(sdeg))]
    else:
        sx, sy, sdeg = (float(v) for v in START_POSE.split(",")) if a.start == "P1" else (x, y, FACING.get(a.start, 0.0))
        cands = start_candidates((sx, sy, math.radians(sdeg)))
        if last and last.get("pose") and math.hypot(last["pose"][0] - x, last["pose"][1] - y) < 1.0:
            cands.insert(0, tuple(float(v) for v in last["pose"][:3]))
            resumed = True
    pose0 = cands[0]
    ran = False

    def show(ev, mission):
        text = {k: v for k, v in ev.items() if k in ("place", "route", "routes", "steps", "obstacle", "text", "seconds", "feasible", "ahead_m", "error", "width", "depth", "xy", "size")}
        print(f"  {ev['sim_time']:6.1f}초  {ev['kind']:14s} {json.dumps(text, ensure_ascii=False) if text else ''}", flush=True)
        if MON["on"]:
            words, big = event_text(ev, mission.llm_calls)
            emit("event", kind=ev["kind"], sim_time=ev["sim_time"], text=words, big=big, place=ev.get("place"), obstacle=ev.get("obstacle"))

    known = twin.remembered()
    print(f"명령: {a.say}\nscene graph: 판 {twin.version}, 전에 본 물체 {known or '없음'}  ({path})")
    emit("hello", command=a.say, robot=a.robot, start=a.start, pose0=[round(v, 3) for v in pose0], vmax=executor.V_MAX, wmax=executor.W_MAX, twin_file=str(path),
         twin=twin.snapshot(), remembered=known, format=executor.planner.REPAIR_FORMAT, view=executor.planner.REPAIR_VIEW)
    sim = fake = robot = None
    truth = []
    handoff = None
    watching = threading.Event()
    try:
        if a.robot == "sim":
            sim = executor.Sim(a.sim)
            sim.setup(pose0 if (a.start_pose or resumed) else (x, y, 0.08), obstacles)
            body = sim
            link = Link(a.link, on_cmd=sim.cmd, seed=int(time.time()))
            link.open()
        else:
            smap = world.StaticMap(json.loads((HERE.parent / "twin" / "sites" / "corridor_1" / "model.json").read_text(encoding="utf-8")))
            if a.robot == "test":                                 # 로봇 자리에 시뮬레이터 속 로봇을 둔다
                sim = executor.Sim(a.sim)
                sim.setup(pose0, obstacles)
                env = TEST_ROS.format(root=HERE.parent)
                fake = subprocess.Popen(["bash", "-c", env + f"exec python -u {HERE.parent}/tests/fake_robot_sim.py --sim {a.sim}"],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                relay = ["bash", "-c", env + f"LR_CMD_TOPIC=/lr_test/cmd_vel LR_SCAN_TOPIC=/lr_test/scan LR_ODOM_TOPIC=/lr_test/odom exec python -u {HERE}/laptop_drive.py"]
                # 놓은 자리를 조금 틀리게 알려 준다: 사람이 손으로 놓을 때처럼. LABRUNNER_TEST_FLIP 을 주면 방향도 거꾸로 알려 준다 (네 방향을 맞춰 보는 것의 시험)
                told = (pose0[0] + 0.15, pose0[1] - 0.12, pose0[2] + math.radians(8) + (math.pi if os.environ.get("LABRUNNER_TEST_FLIP") else 0.0))
                robot = RealRobot(smap, told, cmd_topic="/lr_test/cmd_vel", relay_cmd=relay, v_max=executor.V_MAX, w_max=executor.W_MAX,
                                  candidates=[told] if a.start_pose else start_candidates(told))
            else:
                robot = RealRobot(smap, pose0, v_max=executor.V_MAX, w_max=executor.W_MAX, candidates=cands)
            robot.open()
            body = link = robot
            time.sleep(1.5)
            st = robot.status
            print(f"로봇: 배터리 {st.get('battery')} V, 라이다 초당 {st.get('scan_hz')}번, 로봇의 감시 프로그램 {'켜짐' if st.get('watchdog') else '안 보임'}, "
                  f"명령을 듣는 프로그램 {st.get('cmd_listeners')}개" + (f", 다른 조종 프로그램 {st['other_cmd_senders']}" if st.get("other_cmd_senders") else ""))
            sc0 = robot.obs()["scan"]
            emit("robot", status=st, pose=[round(float(v), 3) for v in sc0["pose"]], loc=sc0.get("loc"), ranges_cm=[int(round(min(max(float(r), 0.0), 20.0) * 100)) for r in sc0["ranges"]],
                 tries=robot.start_tries, pick=robot.start_pick)
            off, q0 = math.hypot(sc0["pose"][0] - x, sc0["pose"][1] - y), (sc0.get("loc") or {}).get("inliers") or 0.0
            print(f"지도에서 찾은 자리 ({sc0['pose'][0]:.2f}, {sc0['pose'][1]:.2f}), 방향 {math.degrees(sc0['pose'][2]):.0f}도: 시작 지점 {a.start} 에서 {off:.2f} m. 라이다 점의 {100 * q0:.0f}% 가 벽에 붙는다")
            if len(robot.start_tries) > 1:
                deg = lambda t: (math.degrees(t["told"][2]) + 180) % 360 - 180      # noqa: E731
                print("  맞춰 본 방향: " + ", ".join(f"{deg(t):.0f}도 → {100 * t['inliers']:.0f}%" for t in robot.start_tries)
                      + f"  (고른 것: {deg(robot.start_tries[robot.start_pick]):.0f}도)")
            if off > 0.6 or q0 < 0.5:                             # 지점에서 멀리 놓였거나 자리를 못 찾았다: 길의 처음부터 따라갈 수 없다
                text = (f"로봇이 시작 지점 {a.start} 에서 너무 멀리 있습니다 ({off:.2f} m). 로봇을 지점에 놓거나 시작하는 지점(--start)을 가까운 지점으로 바꾸세요."
                        if off > 0.6 else "지도에서 로봇의 자리를 찾지 못했습니다. 놓은 자리와 방향(--start-pose)을 확인하세요.")
                print("시작하지 않습니다: " + text)
                emit("refused_start", off_m=round(off, 2), inliers=q0, text=text)
                raise KeyboardInterrupt
            if a.robot == "real":
                if not st.get("watchdog") or not st.get("cmd_listeners"):
                    print("  주의: 로봇의 구동부나 감시 프로그램이 보이지 않습니다. 로봇에서 ~/bringup.sh 를 켰는지 확인하세요.")
                if not a.yes and not ask_enter(f"▶ 로봇이 실제로 움직입니다 (가장 빠를 때 {executor.V_MAX:.2f} m/s). 길에 사람이 서 있지 않게 하고, 멈추려면 Ctrl+C. 시작하려면 Enter", "start"):
                    print("확인을 받지 못해 시작하지 않습니다.")
                    raise KeyboardInterrupt
            elif MON["on"] and not a.yes and not ask_enter("▶ (시험) 시뮬레이터 속 로봇이 움직입니다. 시작하려면 확인", "start"):
                raise KeyboardInterrupt

            def handoff(kind, place, item):
                if a.robot == "test" and a.yes:
                    time.sleep(2.0)
                    return True
                return ask_enter(f"▶ {place} 에서 {item} 을(를) " + ("실어 주세요. 실었으면 Enter" if kind == "wait_load" else "내려 주세요. 내렸으면 Enter"), kind)

            if a.robot == "test":
                def watch():                                      # 채점용: 시뮬레이터의 참 위치와 추정한 위치를 견준다
                    while robot.relay is not None:
                        try:
                            t, e = sim.obs()["scan"]["pose"], robot.obs()["scan"]["pose"]
                            truth.append((math.hypot(t[0] - e[0], t[1] - e[1]), abs(math.degrees((t[2] - e[2] + math.pi) % (2 * math.pi) - math.pi))))
                        except Exception:
                            pass
                        time.sleep(0.2)
                threading.Thread(target=watch, daemon=True).start()
        if a.record and sim is not None:
            sim.record(a.record, view="chase")
        mission = executor.Mission(body, link, twin=twin, brain=executor.LlmBrain(), on_event=show, handoff=handoff, time_limit=420.0 if not real else 900.0)
        if MON["on"]:
            last_cmd, send0 = [0.0, 0.0], link.send

            def send(v, w):                                    # 보는 화면에 보일 마지막 속도 명령을 적어 둔다
                last_cmd[:] = [float(v), float(w)]
                return send0(v, w)
            link.send = send
            threading.Thread(target=monitor, args=(mission, body, sim if a.robot == "test" else None, robot, watching, last_cmd), daemon=True).start()
        ran = True
        res = mission.run(a.say, start=a.start)
    except KeyboardInterrupt:
        print("\n멈춥니다.")
        emit("stopped", why="멈춤")
        res = None
    except RuntimeError as e:                                  # 로봇에 닿지 않는다, 시뮬레이터가 꺼져 있다 등
        print(f"\n시작하지 못했습니다: {e}")
        emit("stopped", why=str(e))
        res = None
    finally:
        watching.set()
        if a.record and sim is not None:
            sim.record(None)
        if robot is not None:
            robot.close()
        elif "link" in locals():
            link.close()
        if fake is not None:
            fake.terminate()
    def remember(place, pose, note):                           # 로봇이 지금 있는 자리를 적어 둔다: 다음 심부름이 여기서 이어 간다
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps({"place": place, "pose": [round(float(v), 4) for v in pose[:3]], "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     "command": a.say, "note": note}, ensure_ascii=False), encoding="utf-8")

    if res is None:
        if ran and robot is not None and robot.poses:          # 가다가 멈췄다: 지점 위가 아닐 수 있다 (자리만 적어 둔다)
            remember(None, robot.poses[-1][1:4], "가다가 멈춤")
        return 1
    twin.save(path)
    remember(res["final_place"], res["final_pose"], res["outcome"])
    for c in res["llm"]:
        print(f"  언어 모델 {c['kind']}: {c['seconds']}초" + (f", 문제 {c['problems']}" if c["problems"] else ""))
    for h in res["twin"]["history"]:
        print(f"  scene graph 판 {h['version']}: {h['text']}")
    why = f" — {res['blocked_reason']}" if res["blocked_reason"] else ""
    if real and res["outcome"] == "link_down":
        why = f" — {robot.why or '통신이 끊겼다'}"
    print(f"끝: {res['outcome']}{why}, {res['sim_seconds']}초, 로봇은 {res['final_place']} 에 있다. scene graph 는 {path} 에 남겼다 (전에 본 물체 {twin.remembered() or '없음'})")
    if real:
        q = [p[4] for p in robot.poses]
        res["localization"] = {"scans": len(q), "inliers_median": round(statistics.median(q), 3) if q else None, "inliers_min": min(q) if q else None, "poses": robot.poses[::5]}
        print(f"위치 추정: 라이다 {len(q)}바퀴, 벽에 붙은 점의 비율 중앙값 {res['localization']['inliers_median']}, 가장 낮을 때 {res['localization']['inliers_min']}")
        if truth:
            d, th = sorted(v[0] for v in truth), sorted(v[1] for v in truth)
            res["localization"]["vs_sim_truth"] = {"n": len(d), "median_m": round(d[len(d) // 2], 3), "p95_m": round(d[int(len(d) * 0.95)], 3), "max_m": round(d[-1], 3),
                                                   "median_deg": round(th[len(th) // 2], 2), "p95_deg": round(th[int(len(th) * 0.95)], 2)}
            v = res["localization"]["vs_sim_truth"]
            print(f"  시뮬레이터의 참 위치와의 차이: 중앙값 {v['median_m']} m, 95% {v['p95_m']} m, 가장 클 때 {v['max_m']} m / 방향 중앙값 {v['median_deg']}도, 95% {v['p95_deg']}도")
    out = HERE / "out" / "live" / f"mission_{a.robot}_{time.strftime('%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(res, command=a.say, robot=a.robot, when=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"기록: {out}")
    emit("result", outcome=res["outcome"], outcome_text=OUTCOME.get(res["outcome"], res["outcome"]), why=why.lstrip(" —"), success=res["outcome"] in ("done", "reported_blocked", "refused"),
         seconds=res["sim_seconds"], final_place=res["final_place"], file=out.name, remembered=twin.remembered(), twin=twin.snapshot(), repairs=res["repairs"],
         safety_stops=res["safety_stops"], llm=[{"kind": c["kind"], "seconds": c["seconds"]} for c in res["llm"]],
         localization={k: v for k, v in (res.get("localization") or {}).items() if k != "poses"} or None)
    return 0 if res["outcome"] in ("done", "reported_blocked", "refused") else 1


if __name__ == "__main__":
    sys.exit(main())
