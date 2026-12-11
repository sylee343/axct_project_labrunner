#!/usr/bin/env python3
"""노트북에서 실행하는 중계 (시뮬레이션 실험용). 서버에서 온 속도 명령을 로봇으로 보내고, 로봇이 돌려보낸 것을 서버로 넘긴다.

서버의 실험 프로그램(exp/link.py)이 SSH 로 이 프로그램을 켜고, 표준 입력과 출력으로 한 줄에 JSON 하나씩 주고받는다.

  입력  {"seq": 12, "v": 0.2, "w": 0.0}      → /lr_shadow/cmd (TwistStamped, frame_id 에 seq) 로 보낸다
  출력  {"type": "echo", "seq": 12, "v": 0.2, "w": 0.0, "hop_ms": 9.1}   로봇이 /lr_shadow/echo 로 돌려보낸 것
                                             (seq 가 -1 이면 로봇의 감시가 낸 0 속도. hop_ms 는 노트북 ↔ 로봇 구간의 왕복 시간)
        {"type": "status", ...}              로봇의 /lr_shadow/status (1초마다)
        {"type": "ready", "robot": true}     로봇의 그림자 명령 받이가 보이는가 (1초마다)

보내는 주제는 /lr_shadow/cmd 하나뿐이다. /cmd_vel 로는 아무것도 보내지 않으므로 실제 로봇은 움직이지 않는다.
로봇 쪽 짝은 robot/shadow_cmd.py 다. 실행 환경은 웹 콘솔과 같다 (source /opt/ros/jazzy/setup.bash; source ~/robot_env.sh).
"""
import json
import os
import sys
import threading
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

# 전달 방식은 로봇 쪽(robot/shadow_cmd.py)과 같아야 한다. 설명은 그 파일에 있다.
RELIABLE = os.environ.get("LR_SHADOW_QOS", "reliable") == "reliable"
QOS = QoSProfile(depth=10) if RELIABLE else QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

out_lock = threading.Lock()


def out(obj):
    with out_lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def main():
    rclpy.init()
    node = Node("lr_shadow_relay")
    pub = node.create_publisher(TwistStamped, "/lr_shadow/cmd", QOS)

    sent = {}                      # seq → 노트북이 보낸 시각

    def on_echo(msg):
        fid = msg.header.frame_id
        seq = int(fid) if fid.isdigit() else -1
        t = sent.pop(seq, None)
        out({"type": "echo", "seq": seq, "v": msg.twist.linear.x, "w": msg.twist.angular.z,
             "hop_ms": round((time.monotonic() - t) * 1000.0, 1) if t is not None else None})

    def on_status(msg):
        try:
            out(dict(json.loads(msg.data), type="status"))
        except ValueError:
            pass

    node.create_subscription(TwistStamped, "/lr_shadow/echo", on_echo, QOS)
    node.create_subscription(String, "/lr_shadow/status", on_status, QOS)
    node.create_timer(1.0, lambda: out({"type": "ready", "robot": pub.get_subscription_count() > 0}))
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    try:
        for line in sys.stdin:
            try:
                d = json.loads(line)
                msg = TwistStamped()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.header.frame_id = str(int(d["seq"]))
                msg.twist.linear.x = float(d["v"])
                msg.twist.angular.z = float(d["w"])
            except (ValueError, KeyError, TypeError):
                continue
            if len(sent) > 200:
                sent.clear()
            sent[int(d["seq"])] = time.monotonic()
            pub.publish(msg)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
