#!/usr/bin/env python3
"""노트북에서 실행하는 실제 주행용 중계. 서버의 실행기가 보낸 속도 명령을 로봇으로 보내고, 로봇의 라이다와 바퀴 기록을 서버로 넘긴다.

서버의 프로그램(exp/robot_io.py)이 SSH 로 이 프로그램을 켜고, 표준 입력과 출력으로 한 줄에 JSON 하나씩 주고받는다.

  입력  {"seq": 12, "v": 0.2, "w": 0.0}      → /cmd_vel (TwistStamped) 로 보낸다. 속도는 한계 안으로 자른다
  출력  {"type": "ack", "seq": 12}            명령을 내보냈다 (서버 ↔ 노트북 구간의 왕복 시간을 재는 데 쓴다)
        {"type": "scan", "t": 초, "scan_s": 한 바퀴 시간, "r": [360칸의 거리, 값이 없으면 0], "odom": [x, y, yaw, v, w], "odom_age": 초}
                                              라이다 한 바퀴마다 (초당 10번). 바퀴 기록은 그때 가장 새것
        {"type": "status", ...}               1초마다: 배터리, /cmd_vel 로 보내는 다른 프로그램, 로봇의 감시 프로그램이 보이는가, 라이다와 바퀴 기록의 빈도

안전
  - 이 프로그램은 실제 로봇을 움직인다. 환경 변수 LR_REAL=1 이 있어야 /cmd_vel 로 보낸다 (없으면 켜지지 않는다). 시험에서는 LR_CMD_TOPIC 으로 다른 주제를 준다.
  - 서버에서 0 이 아닌 명령이 0.5초 넘게 끊기면 0 속도를 보낸다. 로봇 안의 감시(robot/cmd_vel_watchdog.py, 0.6초)와는 따로 돈다.
  - 서버와의 연결이 끊기거나(표준 입력이 닫힘) 프로그램이 끝날 때 0 속도를 세 번 보낸다.
실행 환경은 웹 콘솔과 같다 (source /opt/ros/jazzy/setup.bash; source ~/robot_env.sh). 로봇에서는 구동부를 켜 둔다 (~/bringup.sh: 감시 + 구동부).
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, LaserScan

CMD_TOPIC = os.environ.get("LR_CMD_TOPIC", "/cmd_vel")
SCAN_TOPIC = os.environ.get("LR_SCAN_TOPIC", "/scan")
ODOM_TOPIC = os.environ.get("LR_ODOM_TOPIC", "/odom")
MAX_V = float(os.environ.get("LR_MAX_V", "0.22"))            # 로봇의 한계 (m/s). 서버의 실행기도 같은 한계를 쓴다: 여기는 두 번째 울타리다
MAX_W = float(os.environ.get("LR_MAX_W", "1.5"))             # (rad/s)
TIMEOUT = 0.5                                                # 명령이 이만큼 끊기면 0 속도 (초)
N_OUT = 360

out_lock = threading.Lock()


def out(obj):
    with out_lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def resample(ranges, angle_min, inc, rmin, rmax, n_out=N_OUT):
    """라이다 한 바퀴를 n_out 칸(0도부터 같은 간격)으로 다시 나눈다. 값이 없는 칸은 inf. (mapping/prep_bag.py 의 것과 같다.)

    이 로봇의 라이다(LDS-03)는 한 바퀴의 점 개수가 398~402개로 매번 다르다. 이웃한 두 점의 거리가 비슷하면 그 사이를 곧게 이어 읽고,
    다르면(물체의 가장자리) 더 가까운 각도의 점을 그대로 쓴다. 마지막 점과 다음 바퀴의 첫 점 사이는 간격이 두 배다.
    """
    r = np.asarray(ranges, dtype=np.float64)
    n = len(r)
    res = np.full(n_out, np.inf)
    if n < 8 or inc <= 0:
        return res
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    f = (np.arange(n_out) * (2 * math.pi / n_out) - angle_min) / inc
    f = np.mod(f, 2 * math.pi / inc)
    i0 = np.floor(f).astype(int)
    frac = f - i0
    tail = i0 >= n - 1
    gap = (2 * math.pi / inc) - (n - 1)
    frac = np.where(tail, (f - (n - 1)) / gap, frac)
    i0 = np.where(tail, n - 1, i0)
    i1 = np.where(tail, 0, i0 + 1)
    step = np.where(tail, gap, 1.0) * inc
    r0, r1, ok0, ok1 = r[i0], r[i1], ok[i0], ok[i1]
    with np.errstate(invalid="ignore"):                        # 값이 없는 칸(inf)끼리의 계산은 아래에서 쓰지 않는다
        both = ok0 & ok1 & (np.abs(r0 - r1) <= 0.06 + 0.02 * np.minimum(r0, r1))
        mid = r0 * (1 - frac) + r1 * frac
    res[both] = mid[both]
    near0 = frac <= 0.5
    half = 0.6 * (2 * math.pi / n_out)
    use0 = ~both & ok0 & (near0 | ~ok1) & (frac * step <= half)
    use1 = ~both & ok1 & (~near0 | ~ok0) & ((1 - frac) * step <= half) & ~use0
    res[use0] = r0[use0]
    res[use1] = r1[use1]
    return res


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Drive(Node):
    def __init__(self):
        super().__init__("lr_drive_relay")
        self.pub = self.create_publisher(TwistStamped, CMD_TOPIC, 10)
        self.create_subscription(LaserScan, SCAN_TOPIC, self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, qos_profile_sensor_data)
        self.create_subscription(BatteryState, "/battery_state", self.on_batt, qos_profile_sensor_data)
        self.odom, self.odom_t = None, 0.0
        self.batt = None
        self.n_scan = self.n_odom = 0
        self.moving, self.last_cmd, self.trips = False, 0.0, 0
        self.create_timer(0.05, self.check)
        self.create_timer(1.0, self.status)

    def send(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = max(-MAX_V, min(MAX_V, float(v)))
        msg.twist.angular.z = max(-MAX_W, min(MAX_W, float(w)))
        self.pub.publish(msg)
        self.moving = abs(msg.twist.linear.x) > 1e-4 or abs(msg.twist.angular.z) > 1e-4
        self.last_cmd = time.monotonic()

    def stop(self):
        zero = TwistStamped()
        for _ in range(3):
            zero.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(zero)
        self.moving = False

    def check(self):
        if self.moving and time.monotonic() - self.last_cmd > TIMEOUT:
            self.trips += 1
            self.stop()

    def on_odom(self, msg):
        p, t = msg.pose.pose, msg.twist.twist
        self.odom = [p.position.x, p.position.y, yaw_of(p.orientation), t.linear.x, t.angular.z]
        self.odom_t = time.monotonic()
        self.n_odom += 1

    def on_batt(self, msg):
        self.batt = round(float(msg.voltage), 2)

    def on_scan(self, msg):
        self.n_scan += 1
        if self.odom is None:
            return
        r = resample(msg.ranges, msg.angle_min, msg.angle_increment, max(msg.range_min, 0.05), msg.range_max)
        r = np.where(np.isfinite(r), r, 0.0)
        scan_s = msg.scan_time if msg.scan_time > 0 else msg.time_increment * len(msg.ranges)
        out({"type": "scan", "t": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, "scan_s": round(float(scan_s), 4),
             "r": [round(float(v), 3) for v in r], "odom": [round(v, 4) for v in self.odom], "odom_age": round(time.monotonic() - self.odom_t, 3)})

    def status(self):
        names = sorted({i.node_name for i in self.get_publishers_info_by_topic(CMD_TOPIC)} - {"lr_drive_relay"})
        out({"type": "status", "battery": self.batt, "cmd_topic": CMD_TOPIC, "other_cmd_senders": [n for n in names if n != "cmd_vel_watchdog"],
             "watchdog": "cmd_vel_watchdog" in self.get_node_names(), "cmd_listeners": self.count_subscribers(CMD_TOPIC),
             "cmd_vel_listeners": self.count_subscribers("/cmd_vel"),
             "cmd_vel_senders": sorted({i.node_name for i in self.get_publishers_info_by_topic("/cmd_vel")} - {"lr_drive_relay", "cmd_vel_watchdog"}),
             "scan_hz": self.n_scan, "odom_hz": self.n_odom, "relay_stops": self.trips})
        self.n_scan = self.n_odom = 0


def main():
    if CMD_TOPIC == "/cmd_vel" and os.environ.get("LR_REAL") != "1":
        sys.exit("이 프로그램은 실제 로봇을 움직입니다. 그럴 생각이면 LR_REAL=1 을 주세요 (서버의 exp/mission.py --real 이 그렇게 켭니다).")
    rclpy.init()
    node = Drive()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    try:
        for line in sys.stdin:
            try:
                d = json.loads(line)
                node.send(d["v"], d["w"])
                out({"type": "ack", "seq": int(d["seq"])})
            except (ValueError, KeyError, TypeError):
                continue
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop()
            time.sleep(0.2)
        finally:
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
