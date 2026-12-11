#!/usr/bin/env python3
"""로봇에서 실행하는 '그림자' 명령 받이 (시뮬레이션 실험용). 바퀴는 움직이지 않는다.

시뮬레이션 실험에서 속도 명령이 실제와 같은 길(서버 → 노트북 → Wi-Fi → 로봇)을 지나게 하되, 로봇은 서 있게 하려는 것이다.
움직이는 것은 서버의 Isaac Sim 안에 있는 로봇이고, 그 로봇은 여기서 돌려보낸 명령으로 움직인다.

  - /lr_shadow/cmd (TwistStamped) 를 받아 그대로 /lr_shadow/echo 로 돌려보낸다. frame_id 에 든 보낸 쪽의 번호도 그대로 둔다.
  - 실제 주행 때의 감시 프로그램(cmd_vel_watchdog.py)과 같은 규칙: 0 이 아닌 명령이 0.6초 넘게 끊기면 0 속도를 돌려보낸다
    (frame_id 는 "watchdog"). 통신이 끊기면 실제 로봇이 서는 것처럼 시뮬레이션 속 로봇도 선다.
  - /lr_shadow/status (String, JSON, 1초마다): 받은 명령 수, 끊김 횟수, Wi-Fi 신호, /cmd_vel 을 듣는 프로그램 수.

이 프로그램은 /cmd_vel 로 아무것도 보내지 않는다 (보내는 부분이 없다). 구동부(bringup)를 켜지 않아도 동작한다.

전달 방식 (환경 변수 LR_SHADOW_QOS)
  reliable (기본): 빠진 것을 다시 받는다. 실제 /cmd_vel 이 이 방식이다.
  best_effort: 최신 것만 보낸다. 하나가 빠지면 버리고 다음 것(0.1초 뒤)을 쓴다.
  2026-12-02 에 둘 다 2.5~3분씩 쟀고 둘 다 멈춤이 없었다 (왕복 중앙값 19 ms, 95 % 가 27 ms 안).

주의: 이 프로그램 안에서 오래 걸리는 일을 메시지를 받는 스레드에서 하면 안 된다. Wi-Fi 상태를 읽는 명령(iw)은 가끔 3초쯤 걸린다.
처음에는 그것을 같은 스레드에서 불러서, 그동안 명령을 받지 못해 3~4초씩 끊기는 것처럼 보였다 (통신의 문제가 아니었다). 지금은 다른 스레드에서 읽는다.
실행은 서버의 실험 프로그램(exp/link.py)이 한다. 직접 켤 때:  source ~/labrunner/robot/env.sh && python3 ~/labrunner/robot/shadow_cmd.py
"""
import json
import os
import re
import subprocess
import threading
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

RELIABLE = os.environ.get("LR_SHADOW_QOS", "reliable") == "reliable"
QOS = QoSProfile(depth=10) if RELIABLE else QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


def wifi():
    """지금 쓰는 Wi-Fi 의 신호 세기 (dBm). 못 읽으면 빈 사전."""
    try:
        with open("/proc/net/wireless") as f:
            names = [line.split(":")[0].strip() for line in f.readlines()[2:]]
        for name in names:
            out = subprocess.run(["iw", "dev", name, "link"], capture_output=True, text=True, timeout=2).stdout
            sig = re.search(r"signal:\s*(-?\d+)", out)
            if sig:
                ssid = re.search(r"SSID:\s*(.+)", out)
                rate = re.search(r"tx bitrate:\s*([\d.]+)", out)
                return {"iface": name, "ssid": ssid.group(1).strip() if ssid else "", "signal_dbm": int(sig.group(1)),
                        "tx_mbps": float(rate.group(1)) if rate else None}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {}


class Shadow(Node):
    def __init__(self):
        super().__init__("lr_shadow")
        self.timeout = float(self.declare_parameter("timeout", 0.6).value)
        self.echo = self.create_publisher(TwistStamped, "/lr_shadow/echo", QOS)
        self.stat = self.create_publisher(String, "/lr_shadow/status", QOS)
        self.create_subscription(TwistStamped, "/lr_shadow/cmd", self.on_cmd, QOS)
        self.moving = False
        self.last = 0.0
        self.received = 0
        self.trips = 0
        self.wifi = {}
        self.iw_max = 0.0              # Wi-Fi 상태를 읽는 데 걸린 가장 긴 시간 (초)
        # Wi-Fi 상태는 다른 스레드에서 읽는다: 읽는 명령(iw)이 몇 초씩 걸릴 때가 있어, 같은 스레드에서 읽으면 그동안 명령을 받지 못한다
        threading.Thread(target=self.watch_wifi, daemon=True).start()
        self.create_timer(0.05, self.check)
        self.create_timer(1.0, self.status)
        self.get_logger().info(f"그림자 명령 받이 시작 ({'reliable' if RELIABLE else 'best_effort'}): 받은 명령을 돌려보내기만 한다. 바퀴는 움직이지 않는다")

    def on_cmd(self, msg):
        self.received += 1
        t = msg.twist
        self.moving = abs(t.linear.x) > 1e-4 or abs(t.angular.z) > 1e-4
        self.last = time.monotonic()
        msg.header.stamp = self.get_clock().now().to_msg()        # 로봇이 받은 시각
        self.echo.publish(msg)

    def check(self):
        if not self.moving or time.monotonic() - self.last <= self.timeout:
            return
        self.moving = False
        self.trips += 1
        zero = TwistStamped()
        zero.header.frame_id = "watchdog"
        zero.header.stamp = self.get_clock().now().to_msg()
        self.echo.publish(zero)
        self.get_logger().warning(f"명령이 {self.timeout:.1f}초 넘게 끊겨 0 속도를 돌려보냈습니다 (누적 {self.trips}회)")

    def watch_wifi(self):
        while True:
            t0 = time.monotonic()
            self.wifi = wifi()
            self.iw_max = max(self.iw_max, time.monotonic() - t0)
            time.sleep(5.0)

    def status(self):
        try:
            temp = round(int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000.0, 1)
        except (OSError, ValueError):
            temp = None
        msg = String()
        msg.data = json.dumps({"received": self.received, "trips": self.trips, "wifi": self.wifi, "load": round(os.getloadavg()[0], 2), "temp_c": temp, "iw_max_s": round(self.iw_max, 2),
                               "cmd_vel_listeners": self.count_subscribers("/cmd_vel"), "cmd_vel_senders": self.count_publishers("/cmd_vel")})
        self.stat.publish(msg)


def main():
    rclpy.init()
    node = Shadow()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
