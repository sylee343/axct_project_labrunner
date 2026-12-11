#!/usr/bin/env python3
"""로봇에서 실행하는 속도 명령 감시(watchdog).

TurtleBot3 드라이버는 마지막으로 받은 /cmd_vel 속도를 계속 유지한다. 그래서 명령을 보내던 노트북이
죽거나 Wi-Fi 가 끊기면 로봇은 마지막 속도로 계속 달린다. (OpenCR 의 0.5초 타임아웃은 라즈베리파이
쪽 드라이버가 죽었을 때만 동작한다.) 이 노드는 로봇 안에서 /cmd_vel 을 지켜보다가, 0 이 아닌 명령이
timeout 초 넘게 갱신되지 않으면 0 속도를 보내 로봇을 세운다.

키보드 조종, 웹 조종, Nav2 는 주행 중 초당 10회 이상 명령을 보내므로 정상 주행은 방해하지 않는다.
"""
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class CmdVelWatchdog(Node):
    def __init__(self):
        super().__init__("cmd_vel_watchdog")
        self.timeout = float(self.declare_parameter("timeout", 0.6).value)
        self.pub = self.create_publisher(TwistStamped, "cmd_vel", 10)
        self.create_subscription(TwistStamped, "cmd_vel", self.on_cmd, 10)
        self.moving = False        # 마지막으로 본 명령이 0 이 아닌가
        self.last = 0.0            # 그 명령을 받은 시각
        self.trips = 0
        self.create_timer(0.05, self.check)
        self.get_logger().info(f"속도 명령 감시 시작: {self.timeout:.1f}초 넘게 끊기면 로봇을 세운다")

    def on_cmd(self, msg):
        t = msg.twist
        if abs(t.linear.x) > 1e-4 or abs(t.angular.z) > 1e-4:
            self.moving = True
            self.last = time.monotonic()
        else:
            self.moving = False    # 0 명령(자기가 보낸 것 포함)을 보면 감시를 푼다

    def check(self):
        if not self.moving or time.monotonic() - self.last <= self.timeout:
            return
        self.moving = False
        self.trips += 1
        zero = TwistStamped()
        for _ in range(3):
            zero.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(zero)
        self.get_logger().warning(
            f"속도 명령이 {self.timeout:.1f}초 넘게 끊겨 로봇을 세웠습니다 (누적 {self.trips}회)")


def main():
    rclpy.init()
    node = CmdVelWatchdog()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
