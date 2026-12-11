#!/usr/bin/env python3
"""주행 기록을 지도 만들기에 맞게 다듬는다 (서버, conda 환경 labrunner_ros). 실행은 build_map.sh 가 한다.

    python prep_bag.py <기록 폴더> <작업 폴더>

하는 일
  1. 라이다 값을 360칸(1도 간격)으로 다시 나눈다. 이 로봇의 라이다(LDS-03)는 한 바퀴의 점 개수가 400~402개로 매번 달라서,
     지도 프로그램(slam_toolbox)이 개수가 다른 그림을 버린다.
  2. 지도 만들기에 필요한 토픽만 새 기록(<작업 폴더>/prep)으로 옮긴다.
  3. 뒤 단계가 ROS 없이 쓰도록 라이다 값과 주행 기록(odom)을 <작업 폴더>/scans.npz, odom.npz 로 남긴다.
  4. 주행 요약을 <작업 폴더>/drive.json 에 적는다: 시간, 거리, 속도, 끊긴 구간, 버튼 표시, 배터리.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from rosidl_runtime_py.utilities import get_message

N_OUT = 360
KEEP = ("/scan", "/tf", "/tf_static", "/odom", "/imu", "/joy", "/cmd_vel", "/labrunner/tag")
TAG_BUTTONS = {0: ("door", "문", "A"), 1: ("place", "지점", "B"), 2: ("object", "물체", "X")}
BTN_UNDO = 3


def resample(ranges, angle_min, inc, rmin, rmax, n_out=N_OUT):
    """라이다 한 바퀴를 n_out 칸(0도부터 같은 간격)으로 다시 나눈다. 값이 없는 칸은 inf.

    이웃한 두 점의 거리가 비슷하면 그 사이를 곧게 이어 읽고, 다르면(물체의 가장자리) 더 가까운 각도의 점을 그대로 쓴다.
    마지막 점과 다음 바퀴의 첫 점 사이는 간격이 두 배다(LDS-03 은 간격이 2π/(점 개수+1) 이다).
    """
    r = np.asarray(ranges, dtype=np.float64)
    n = len(r)
    out = np.full(n_out, np.inf)
    if n < 8 or inc <= 0:
        return out
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    f = (np.arange(n_out) * (2 * math.pi / n_out) - angle_min) / inc      # 입력 점 번호(소수)
    f = np.mod(f, 2 * math.pi / inc)
    i0 = np.floor(f).astype(int)
    frac = f - i0
    tail = i0 >= n - 1                                                   # 마지막 점을 지난 칸
    gap = (2 * math.pi / inc) - (n - 1)                                  # 마지막 점에서 다음 바퀴 첫 점까지 (점 간격 단위)
    frac = np.where(tail, (f - (n - 1)) / gap, frac)
    i0 = np.where(tail, n - 1, i0)
    i1 = np.where(tail, 0, i0 + 1)
    step = np.where(tail, gap, 1.0) * inc                                # 두 점 사이의 각도
    r0, r1, ok0, ok1 = r[i0], r[i1], ok[i0], ok[i1]
    both = ok0 & ok1 & (np.abs(r0 - r1) <= 0.06 + 0.02 * np.minimum(r0, r1))
    out[both] = (r0 * (1 - frac) + r1 * frac)[both]
    near0 = frac <= 0.5
    half = 0.6 * (2 * math.pi / n_out)                                   # 이보다 먼 각도의 점은 쓰지 않는다
    use0 = ~both & ok0 & (near0 | ~ok1) & (frac * step <= half)
    use1 = ~both & ok1 & (~near0 | ~ok0) & ((1 - frac) * step <= half) & ~use0
    out[use0] = r0[use0]
    out[use1] = r1[use1]
    return out


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def gaps(stamps, limit):
    s = np.asarray(stamps)
    if len(s) < 2:
        return []
    d = np.diff(s)
    return [(round(float(s[i] - s[0]), 2), round(float(d[i]), 2)) for i in np.where(d > limit)[0]]


def tags_from_joy(joy):
    """/joy 의 버튼 값에서 표시를 다시 골라낸다 (표시 프로그램이 꺼져 있었을 때를 대비한 확인용)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot"))
    from tag_buttons import Tagger
    tg, out = Tagger(), []
    for t, buttons in joy:
        for ev in tg.on_buttons(buttons, t):
            ev["stamp"] = t
            out.append(ev)
    return out


def apply_undo(events):
    """취소(undo)를 반영해 남은 표시만 돌려준다."""
    live = {}
    for ev in events:
        if ev.get("kind") == "undo":
            live.pop(ev.get("undo_of"), None)
        else:
            live[ev["seq"]] = ev
    return [live[k] for k in sorted(live)]


def main():
    src, work = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    if not (src / "metadata.yaml").exists():
        # 전원이 꺼지는 등으로 기록이 닫히지 않은 경우: 파일들에서 목록을 다시 만든다
        print("기록이 닫히지 않았습니다. 목록을 다시 만듭니다 (ros2 bag reindex).", flush=True)
        if subprocess.run(["ros2", "bag", "reindex", "-s", "mcap", str(src)]).returncode != 0:
            sys.exit("기록을 읽을 수 없습니다. 마지막 파일이 깨졌으면 그 파일을 다른 곳으로 옮기고 다시 해 보세요.")
    dst = work / "prep"
    if dst.exists():
        sys.exit(f"{dst} 가 이미 있습니다. 작업 폴더를 새로 정해 다시 실행하세요.")

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(src), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    topics = {t.name: t for t in reader.get_all_topics_and_types()}
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(dst), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for name in KEEP:
        if name in topics:
            writer.create_topic(topics[name])
    cls = {n: get_message(topics[n].type) for n in ("/scan", "/odom", "/joy", "/labrunner/tag", "/battery_state", "/cmd_vel")
           if n in topics}

    scan_t, scan_r, scan_n, odom, joy, tag_events, volts, cmd_n = [], [], [], [], [], [], [], 0
    t_first = t_last = None
    while reader.has_next():
        name, data, ts = reader.read_next()
        t_first = ts if t_first is None else t_first
        t_last = ts
        if name == "/scan":
            m = deserialize_message(data, cls[name])
            r = resample(m.ranges, m.angle_min, m.angle_increment, max(m.range_min, 0.05), m.range_max)
            scan_n.append(len(m.ranges))
            m.angle_min, m.angle_increment = 0.0, 2 * math.pi / N_OUT
            m.angle_max = (N_OUT - 1) * m.angle_increment
            m.time_increment = (m.scan_time / N_OUT) if m.scan_time > 0 else 0.0
            m.ranges = [float(v) for v in r]
            m.intensities = []
            data = serialize_message(m)
            scan_t.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            scan_r.append(np.where(np.isfinite(r), r, 0.0).astype(np.float32))
        elif name == "/odom":
            m = deserialize_message(data, cls[name])
            p = m.pose.pose
            odom.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.position.x, p.position.y, yaw_of(p.orientation),
                         m.twist.twist.linear.x, m.twist.twist.angular.z))
        elif name == "/joy":
            m = deserialize_message(data, cls[name])
            joy.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, tuple(m.buttons)))
        elif name == "/labrunner/tag":
            try:
                ev = json.loads(deserialize_message(data, cls[name]).data)
                ev.setdefault("stamp", ts * 1e-9)
                tag_events.append(ev)
            except (ValueError, TypeError):
                pass
        elif name == "/battery_state":
            if len(volts) == 0 or ts - volts[-1][0] > 5e9:
                volts.append((ts, deserialize_message(data, cls[name]).voltage))
        elif name == "/cmd_vel":
            cmd_n += 1
        if name in KEEP:
            writer.write(name, data, ts)
    del writer

    if not scan_t or len(odom) < 2:
        sys.exit("기록에 라이다(/scan)나 주행 기록(/odom)이 없습니다.")
    scan_t, odom = np.array(scan_t), np.array(odom)
    np.savez_compressed(work / "scans.npz", t=scan_t, r=np.array(scan_r))
    np.savez_compressed(work / "odom.npz", odom=odom)

    step = np.hypot(np.diff(odom[:, 1]), np.diff(odom[:, 2]))
    dyaw = (np.diff(odom[:, 3]) + math.pi) % (2 * math.pi) - math.pi
    w = odom[:, 5]
    spikes = np.abs(w) > 10.0                    # 자이로 각도가 ±180도를 넘는 순간 odom 의 각속도 값이 한 번 크게 튄다
    joy_tags = tags_from_joy(joy)
    source = "tag" if tag_events else "joy"
    events = tag_events if tag_events else joy_tags
    final = apply_undo(events)
    info = {
        "start_unix": float(t_first) * 1e-9, "duration_s": round((t_last - t_first) * 1e-9, 1),
        "scan": {"count": int(len(scan_t)), "hz": round(len(scan_t) / max(scan_t[-1] - scan_t[0], 1e-6), 2),
                 "points_per_scan": {str(k): int(v) for k, v in zip(*np.unique(scan_n, return_counts=True))},
                 "valid_fraction": round(float(np.mean(np.array(scan_r) > 0)), 3), "gaps_over_0.5s": gaps(scan_t, 0.5)},
        "odom": {"count": int(len(odom)), "hz": round(len(odom) / max(odom[-1, 0] - odom[0, 0], 1e-6), 2),
                 "path_m": round(float(step.sum()), 2),
                 "net_m": round(float(math.hypot(odom[-1, 1] - odom[0, 1], odom[-1, 2] - odom[0, 2])), 2),
                 "turned_deg": round(float(np.degrees(np.abs(dyaw).sum())), 0),
                 "max_speed": round(float(np.abs(odom[:, 4]).max()), 3),
                 "max_turn_rate": round(float(np.abs(w[~spikes]).max()), 2) if (~spikes).any() else None,
                 "twist_spikes": int(spikes.sum()), "gaps_over_0.5s": gaps(odom[:, 0], 0.5)},
        "joy_messages": len(joy), "cmd_vel_messages": cmd_n,
        "battery_v": {"start": round(volts[0][1], 2), "end": round(volts[-1][1], 2),
                      "min": round(min(v for _, v in volts), 2)} if volts else None,
        "tags": {"source": source, "pressed": sum(1 for e in events if e.get("kind") != "undo"),
                 "undone": sum(1 for e in events if e.get("kind") == "undo"),
                 "from_tag_topic": len(apply_undo(tag_events)), "from_joy_buttons": len(apply_undo(joy_tags)),
                 "final": [{"seq": e["seq"], "kind": e["kind"], "button": e.get("button"), "stamp": e["stamp"]} for e in final]},
    }
    (work / "drive.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    o, s, tg = info["odom"], info["scan"], info["tags"]
    print(f"주행: {info['duration_s']}초, 간 거리 {o['path_m']} m, 돈 각도 {o['turned_deg']:.0f}도, 최고 {o['max_speed']} m/s")
    print(f"라이다 {s['count']}장 ({s['hz']} Hz, 값이 있는 칸 {s['valid_fraction'] * 100:.0f} %), 주행 기록 {o['count']}개 ({o['hz']} Hz)")
    if s["gaps_over_0.5s"] or o["gaps_over_0.5s"]:
        print(f"  끊긴 구간(0.5초 넘게): 라이다 {len(s['gaps_over_0.5s'])}곳, 주행 기록 {len(o['gaps_over_0.5s'])}곳")
    print(f"버튼 표시: {len(final)}개 남음 (누름 {tg['pressed']}, 취소 {tg['undone']}. 표시 프로그램 {tg['from_tag_topic']}개, 버튼 값으로 다시 센 것 {tg['from_joy_buttons']}개)")
    if info["battery_v"]:
        print(f"배터리: {info['battery_v']['start']} V → {info['battery_v']['end']} V")


if __name__ == "__main__":
    main()
