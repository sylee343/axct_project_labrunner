#!/usr/bin/env python3
"""실제 주행을 시작하기 전의 점검 (서버에서 실행. axct_project 의 python). 로봇은 움직이지 않는다.

    python exp/real_check.py [--start-pose 0.03,0.03,4.6] [--seconds 8]

로봇에서 구동부를 켜고(~/bringup.sh), 로봇을 시작 자리(기본은 1015호 문 안 P1, 문 쪽을 보게)에 놓은 뒤 돌린다.
이 프로그램은 /cmd_vel 로 아무것도 보내지 않는다: 중계를 시험용 주제(/lr_test/cmd_vel)로 켜서 로봇의 라이다와 바퀴 기록만 받아 본다.
  1. 노트북까지의 길과 왕복 시간
  2. 라이다와 바퀴 기록이 오는가 (초당 10번쯤), 배터리, 로봇의 감시 프로그램, /cmd_vel 을 듣는 구동부, 다른 조종 프로그램이 켜져 있지 않은가
  3. 지도에서 자리를 찾았는가 (벽에 붙은 점의 비율), 서 있는 동안 추정한 자리가 흔들리지 않는가
  4. 지금 라이다에 지도에 없는 것이 보이는가 (가까이 선 사람도 잡힌다)
  5. 언어 모델 서버가 켜져 있고 답하는가
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import executor  # noqa: E402
import world  # noqa: E402
from executor import planner  # noqa: E402
from robot_io import RealRobot, start_candidates  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="실제 주행 전의 점검 (로봇은 움직이지 않는다)")
    ap.add_argument("--start-pose", default="0.03,0.03,4.6", help="로봇을 놓은 자리 x,y,방향(도)")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--relay-test", action="store_true", help="(시험용) 서버 안의 가짜 로봇과 잇는다")
    a = ap.parse_args()
    sx, sy, sdeg = (float(v) for v in a.start_pose.split(","))
    smap = world.StaticMap(json.loads((HERE.parent / "twin" / "sites" / "corridor_1" / "model.json").read_text(encoding="utf-8")))
    ok_all = True

    def line(ok, text):
        nonlocal ok_all
        ok_all = ok_all and ok is not False
        print(f"  {'○' if ok else ('·' if ok is None else '✕')} {text}", flush=True)

    relay = None
    if a.relay_test:
        env = f"export LABRUNNER_SIM_DOMAIN=34; source {HERE.parent}/sim/ros_env.sh > /dev/null 2>&1; "
        relay = ["bash", "-c", env + f"LR_CMD_TOPIC=/lr_test/cmd_vel LR_SCAN_TOPIC=/lr_test/scan LR_ODOM_TOPIC=/lr_test/odom exec python -u {HERE}/laptop_drive.py"]
    robot = RealRobot(smap, (sx, sy, math.radians(sdeg)), cmd_topic="/lr_test/cmd_vel", relay_cmd=relay, log=lambda m: None,
                      candidates=start_candidates((sx, sy, math.radians(sdeg))))       # 방향은 네 쪽을 맞춰 보고 가장 잘 맞는 것을 고른다
    print("1. 노트북과 로봇")
    try:
        robot.open(wait=30.0)
    except RuntimeError as e:
        line(False, str(e))
        return 1
    try:
        t0 = time.monotonic()
        poses, novel = [], []
        while time.monotonic() - t0 < a.seconds:
            robot.send(0.0, 0.0)                               # 시험용 주제로 0 속도만 보낸다 (왕복 시간을 재려는 것)
            sc = robot.obs()["scan"]
            poses.append(sc["pose"])
            novel = world.find_clusters(smap, sc)
            time.sleep(0.1)
        st, ls = robot.status, robot.stats()
        line(True, f"라이다가 들어온다: 초당 {st.get('scan_hz')}번, 바퀴 기록 초당 {st.get('odom_hz')}번")
        line(bool(ls.get("rtt_ms")), f"서버 ↔ 노트북 왕복 {ls['rtt_ms']['median'] if ls.get('rtt_ms') else '?'} ms (가장 길 때 {ls['rtt_ms']['max'] if ls.get('rtt_ms') else '?'} ms)")
        v = st.get("battery")
        line(None if v is None else v > 11.0, f"배터리 {v} V" + ("" if v is None or v > 11.0 else "  (낮다: 충전하고 시작)"))
        line(bool(st.get("watchdog")), "로봇의 감시 프로그램(cmd_vel_watchdog)이 " + ("켜져 있다" if st.get("watchdog") else "보이지 않는다: 로봇에서 ~/bringup.sh 로 켰는지 확인"))
        line(bool(st.get("cmd_vel_listeners")), f"/cmd_vel 을 듣는 프로그램 {st.get('cmd_vel_listeners')}개" + ("" if st.get("cmd_vel_listeners") else "  (구동부가 꺼져 있다)"))
        others = st.get("cmd_vel_senders") or []
        line(not others, "다른 조종 프로그램이 /cmd_vel 로 보내고 있지 않다" if not others else f"다른 프로그램이 /cmd_vel 로 보내고 있다: {others}  (웹 콘솔, 컨트롤러 조종을 끄고 시작)")
        print("2. 지도 위의 자리")
        q = robot.loc.quality
        x, y, th = poses[-1]
        line(q["inliers"] >= 0.6, f"찾은 자리 ({x:.2f}, {y:.2f}), 방향 {math.degrees(th):.0f}도. 라이다 점의 {100 * q['inliers']:.0f}% 가 지도의 벽에 붙는다"
             + ("" if q["inliers"] >= 0.6 else "  (낮다: 놓은 자리와 방향이 --start-pose 와 많이 다르거나 지도와 다른 곳이다)"))
        if len(poses) > 20:
            jit = max(statistics.pstdev(p[0] for p in poses[10:]), statistics.pstdev(p[1] for p in poses[10:]))
            line(jit < 0.02, f"서 있는 동안 추정한 자리의 흔들림 {100 * jit:.1f} cm")
        off, turn = math.hypot(x - sx, y - sy), abs((math.degrees(th) - sdeg + 180) % 360 - 180)
        far = off > 0.6                                         # 처음에 찾는 범위(0.6 m)를 넘었다: 찾은 자리를 믿기 어렵고, 지점에서 떨어져 출발하게 된다
        line(False if far else None, f"알려 준 자리 ({sx:.2f}, {sy:.2f}, {sdeg:.0f}도) 와의 차이 {off:.2f} m, {turn:.0f}도"
             + ("  (너무 멀다: 로봇을 시작 지점에 다시 놓거나 --start-pose 를 놓은 자리에 맞춘다)" if far else ""))
        if robot.start_pick:
            line(None, "방향은 알려 준 것과 다른 쪽이 라이다에 더 잘 맞았다: " + ", ".join(f"{math.degrees(t['told'][2]):.0f}도 → {100 * t['inliers']:.0f}%" for t in robot.start_tries))
        print("3. 지금 보이는 것")
        big = [c for c in novel if c["n"] >= 4]
        line(None, "지도에 없는 것이 보이지 않는다" if not big else "지도에 없는 것 " + ", ".join(f"({c['x']:.1f}, {c['y']:.1f}) 로봇에서 {math.hypot(c['x'] - x, c['y'] - y):.1f} m" for c in big[:5])
             + "  (가까이 선 사람도 잡힌다. 갈 길 위에 있으면 장애물로 다룬다)")
    finally:
        robot.close()
    print("4. 언어 모델")
    try:
        _base, _key, model = planner.server()
        t0 = time.time()
        r = planner.plan("1014호에 물건을 가져다 두고 와", stream=True)
        line(not r["problems"], f"{model} 이 답한다: 계획 {r['seconds']}초" + ("" if not r["problems"] else f", 검사에 걸림 {r['problems']}"))
        if "fast" in model or "suffix" in model:
            line(r["seconds"] < 2.5, "데워져 있다" if r["seconds"] < 2.5 else "느리다: python3 exp/warm_llm.py 로 한 번 데운다")
    except Exception as e:
        line(False, f"언어 모델 서버가 답하지 않는다 ({type(e).__name__}: {e}). bash llm/serve.sh start gemma4-31b-qat-fast-int8")
    print("모두 괜찮다. 주행: python exp/mission.py \"...\" --robot real --vmax 0.12" if ok_all else "✕ 표시를 먼저 풀고 다시 점검한다.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
