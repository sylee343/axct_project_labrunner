#!/usr/bin/env python3
"""가짜 로봇: Isaac Sim 속 로봇을 실제 로봇과 같은 ROS 2 주제로 내놓는다 (서버에서 실행. 실제 주행 프로그램을 로봇 없이 끝까지 시험할 때 쓴다).

    source sim/ros_env.sh && python tests/fake_robot_sim.py [--sim http://127.0.0.1:8091] [--prefix /lr_test]

  /lr_test/scan     (LaserScan)     시뮬레이터의 가상 라이다 (360칸, 초당 10번)
  /lr_test/odom     (Odometry)      바퀴 기록 흉내: 참 움직임에 실제처럼 어긋남을 넣어 쌓는다 (거리 +3%, 회전 +2%, 1 m 마다 0.3도 틀어짐). 전원을 켠 자리가 (0, 0, 0)
  /lr_test/cmd_vel  (TwistStamped)  받아서 시뮬레이터 속 로봇에 넣는다. 0.6초 넘게 끊기면 0 속도 (로봇의 감시 프로그램과 같다)

실제 로봇의 주제(/scan, /odom, /cmd_vel)는 쓰지 않는다. 시뮬레이터가 아는 참 위치는 내보내지 않는다: 주행 프로그램은 라이다와 바퀴 기록만으로 자리를 찾아야 한다.
"""
import argparse
import http.client
import json
import math
import time
from urllib.parse import urlparse

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Fake(Node):
    def __init__(self, sim, prefix):
        super().__init__("lr_fake_robot")
        u = urlparse(sim)
        self.host, self.port = u.hostname, u.port
        self.conn = None
        self.scan_pub = self.create_publisher(LaserScan, prefix + "/scan", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, prefix + "/odom", qos_profile_sensor_data)
        self.create_subscription(TwistStamped, prefix + "/cmd_vel", self.on_cmd, 10)
        self.seq, self.true, self.t_true = -1, None, 0.0
        self.odom = [0.0, 0.0, 0.0]
        self.moving, self.last_cmd = False, 0.0
        self.create_timer(0.02, self.poll)
        self.create_timer(0.05, self.watch)
        self.get_logger().info(f"가짜 로봇: 시뮬레이터 {sim} 를 {prefix}/scan, {prefix}/odom, {prefix}/cmd_vel 로 잇는다")

    def call(self, method, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        for attempt in (0, 1):
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=3)
            try:
                self.conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
                return json.loads(self.conn.getresponse().read())
            except (OSError, http.client.HTTPException, ValueError):
                self.conn.close()
                self.conn = None
                if attempt:
                    return None
        return None

    def on_cmd(self, msg):
        v, w = msg.twist.linear.x, msg.twist.angular.z
        self.moving = abs(v) > 1e-4 or abs(w) > 1e-4
        self.last_cmd = time.monotonic()
        self.call("POST", "/api/cmd", {"v": v, "w": w})

    def watch(self):
        if self.moving and time.monotonic() - self.last_cmd > 0.6:
            self.moving = False
            self.call("POST", "/api/cmd", {"v": 0.0, "w": 0.0})

    def poll(self):
        ob = self.call("GET", "/api/exp/obs")
        sc = (ob or {}).get("scan")
        if not sc or sc["seq"] == self.seq:
            return
        self.seq = sc["seq"]
        x, y, yaw = sc["pose"]
        v = w = 0.0
        if self.true is not None:
            dt = max(sc["sim_time"] - self.t_true, 1e-3)
            dx, dy = x - self.true[0], y - self.true[1]
            c, s = math.cos(-self.true[2]), math.sin(-self.true[2])
            fx, fy, dth = c * dx - s * dy, s * dx + c * dy, wrap(yaw - self.true[2])
            if math.hypot(fx, fy) > 1.0:                           # 시뮬레이터가 로봇을 옮겨 놓았다: 바퀴 기록은 그대로 둔다
                fx = fy = dth = 0.0
            fx, fy = fx * 1.03, fy * 1.03                          # 실제 바퀴 기록처럼 조금씩 어긋나게
            dth = dth * 1.02 + math.radians(0.3) * math.hypot(fx, fy)
            c, s = math.cos(self.odom[2]), math.sin(self.odom[2])
            self.odom = [self.odom[0] + c * fx - s * fy, self.odom[1] + s * fx + c * fy, wrap(self.odom[2] + dth)]
            v, w = fx / dt, dth / dt
        self.true, self.t_true = (x, y, yaw), sc["sim_time"]
        now = self.get_clock().now().to_msg()
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = now, "odom", "base_footprint"
        od.pose.pose.position.x, od.pose.pose.position.y = self.odom[0], self.odom[1]
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(self.odom[2] / 2), math.cos(self.odom[2] / 2)
        od.twist.twist.linear.x, od.twist.twist.angular.z = v, w
        self.odom_pub.publish(od)
        ls = LaserScan()
        ls.header.stamp, ls.header.frame_id = now, "base_scan"
        n = len(sc["ranges"])
        ls.angle_min, ls.angle_increment, ls.angle_max = 0.0, 2 * math.pi / n, 2 * math.pi * (n - 1) / n
        ls.time_increment, ls.scan_time = 0.0, 0.0                 # 시뮬레이터의 라이다는 한순간에 잰다: 움직임을 펼 것이 없다
        ls.range_min, ls.range_max = 0.1, 12.0
        ls.ranges = [float(r) if 0.1 < r < 11.9 else float("inf") for r in sc["ranges"]]
        self.scan_pub.publish(ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="http://127.0.0.1:8091")
    ap.add_argument("--prefix", default="/lr_test")
    a = ap.parse_args()
    if not a.prefix.startswith("/lr_test"):
        raise SystemExit("가짜 로봇은 /lr_test 로 시작하는 주제만 쓴다")
    rclpy.init()
    node = Fake(a.sim, a.prefix)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.call("POST", "/api/cmd", {"v": 0.0, "w": 0.0})
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
