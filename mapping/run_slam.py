#!/usr/bin/env python3
"""다듬은 기록을 틀어 주며 slam_toolbox 로 지도를 만든다 (서버, conda 환경 labrunner_ros). 실행은 build_map.sh 가 한다.

    python run_slam.py <작업 폴더> [--rate 3.0]

<작업 폴더>/prep 의 기록을 실제보다 빠르게 틀고, 그동안 지도 프로그램이 낸 지도와 로봇 자세를 받아 둔다.
남기는 것 (<작업 폴더>/slam/):
  grid.npz        지도 원본 (칸마다 -1 모름, 0 빈 곳 ~ 100 막힌 곳), 해상도, 원점
  slam_poses.csv  라이다 그림마다 그 순간 지도 프로그램이 알던 로봇 자세 (나중에 지도가 고쳐지기 전의 값이다)
  slam.log        지도 프로그램의 출력
  slam_info.json  걸린 시간, 받은 그림 수, 밀림 경고
이 서버 안에서만 통신한다 (build_map.sh 가 도메인 33 으로 정한다). 실제 로봇과는 연결되지 않는다.
"""
import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

HERE = Path(__file__).resolve().parent


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stop_group(p, name):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGINT)
        p.wait(timeout=15)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        print(f"  {name} 를 강제로 껐습니다.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--rate", type=float, default=3.0, help="기록을 트는 속도 (실제의 몇 배)")
    args = ap.parse_args()
    work = Path(args.work).resolve()
    out = work / "slam"
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("ROS_DISCOVERY_SERVER") or os.environ.get("ROS_DOMAIN_ID") == "30":
        sys.exit("실제 로봇 설정이 켜진 터미널입니다. 여기서는 돌리지 않습니다.")

    t_wall = time.monotonic()
    slam = play = None
    log = open(out / "slam.log", "w")
    rclpy.init()
    node = Node("lr_map_collector", parameter_overrides=[Parameter("use_sim_time", value=True)])
    buf = Buffer(cache_time=Duration(seconds=36000))
    TransformListener(buf, node)
    stamps, pending, poses = [], [], {}
    maps = {"msg": None, "n": 0, "hash": None, "same": 0, "t": 0.0}

    def on_scan(m):
        t = Time.from_msg(m.header.stamp)
        stamps.append(t.nanoseconds)
        pending.append(t)

    def on_map(m):
        h = hashlib.md5(bytes(np.asarray(m.data, dtype=np.int8))).hexdigest()
        maps["same"] = maps["same"] + 1 if h == maps["hash"] else 0
        maps.update(msg=m, n=maps["n"] + 1, hash=h, t=time.monotonic())

    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    node.create_subscription(OccupancyGrid, "/map", on_map,
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                        durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def resolve(final=False):
        """받아 둔 그림 시각마다 로봇 자세(map → base_footprint)를 찾는다. 아직 계산되지 않은 것은 다음에 다시 본다."""
        keep = []
        for t in pending:
            try:
                tr = buf.lookup_transform("map", "base_footprint", t).transform
                poses[t.nanoseconds] = (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
            except TransformException:
                if not final:
                    keep.append(t)
        pending[:] = keep[-3000:]

    def spin(secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    try:
        print("지도 프로그램을 켭니다", flush=True)
        slam = subprocess.Popen(["ros2", "launch", "slam_toolbox", "online_sync_launch.py",
                                 f"slam_params_file:={HERE / 'slam_params.yaml'}", "use_sim_time:=true"],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        cli = node.create_client(GetState, "/slam_toolbox/get_state")
        active, t_end = False, time.monotonic() + 60
        while time.monotonic() < t_end and not active:
            if slam.poll() is not None:
                break
            if cli.wait_for_service(timeout_sec=0.5):
                fut = cli.call_async(GetState.Request())
                rclpy.spin_until_future_complete(node, fut, timeout_sec=2.0)
                active = fut.done() and fut.result() is not None and fut.result().current_state.label == "active"
            spin(0.2)
        if not active:
            sys.exit(f"지도 프로그램이 준비되지 않았습니다. {out / 'slam.log'} 를 보세요.")
        spin(1.5)

        print(f"기록을 {args.rate:g}배 속도로 틉니다", flush=True)
        play = subprocess.Popen(["ros2", "bag", "play", str(work / "prep"), "--clock", "200", "--rate", str(args.rate),
                                 "--disable-keyboard-controls", "--delay", "1.0"],
                                stdout=open(out / "play.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        last = time.monotonic()
        while play.poll() is None:
            spin(0.25)
            resolve()
            if time.monotonic() - last > 10:
                last = time.monotonic()
                print(f"  그림 {len(stamps)}장, 자세 {len(poses)}개, 지도 {maps['n']}번 받음", flush=True)
        if play.returncode != 0:
            sys.exit(f"기록을 틀다가 멈췄습니다 (종료 코드 {play.returncode}). {out / 'play.log'} 를 보세요.")

        # 기록이 끝난 뒤에도 밀린 그림을 마저 처리하고 지도를 다시 그린다. 지도가 두 번 연달아 같으면 끝난 것으로 본다.
        print("남은 처리를 기다립니다", flush=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 180:
            spin(0.5)
            resolve()
            if time.monotonic() - t0 > 8 and maps["same"] >= 2:
                break
        resolve(final=True)
        if maps["msg"] is None:
            sys.exit(f"지도를 받지 못했습니다. {out / 'slam.log'} 를 보세요.")

        m = maps["msg"]
        grid = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        np.savez_compressed(out / "grid.npz", grid=grid, resolution=m.info.resolution,
                            origin=np.array([m.info.origin.position.x, m.info.origin.position.y]))
        with open(out / "slam_poses.csv", "w") as f:
            f.write("t,x,y,yaw\n")
            for ns in sorted(poses):
                x, y, th = poses[ns]
                f.write(f"{ns * 1e-9:.6f},{x:.4f},{y:.4f},{th:.5f}\n")
        log.flush()
        text = (out / "slam.log").read_text(errors="replace")
        info = {"rate": args.rate, "wall_s": round(time.monotonic() - t_wall, 1), "scans_seen": len(stamps),
                "poses": len(poses), "map_messages": maps["n"], "map_cells": [int(m.info.width), int(m.info.height)],
                "resolution": float(m.info.resolution), "queue_warnings": text.count("Queue size has grown"),
                "dropped_scans": text.count("range readings, expected"), "errors": text.count("[ERROR]")}
        (out / "slam_info.json").write_text(json.dumps(info, indent=1))
        print(f"지도 {m.info.width}x{m.info.height}칸 ({m.info.width * m.info.resolution:.1f} x {m.info.height * m.info.resolution:.1f} m), "
              f"그림 {len(stamps)}장 중 자세 {len(poses)}개, 밀림 경고 {info['queue_warnings']}번, 버린 그림 {info['dropped_scans']}장, "
              f"{info['wall_s']:.0f}초 걸림", flush=True)
    finally:
        stop_group(play, "기록 재생")
        stop_group(slam, "지도 프로그램")
        log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
