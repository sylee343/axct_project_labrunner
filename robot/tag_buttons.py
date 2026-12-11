#!/usr/bin/env python3
"""주행 중에 컨트롤러 버튼으로 표시를 남긴다 (지도 만들 때 문, 지점, 물체의 자리를 적어 두는 용도). map_drive.sh 가 켠다.

  A   문      문틀 사이를 지나는 순간에 누른다
  B   지점    출발점, 도착점처럼 이름을 붙일 자리에서 누른다
  X   물체    책상, 캐비닛처럼 적어 둘 것 바로 앞에서 누른다
  Y   취소    방금 남긴 표시 하나를 지운다

누르면 /labrunner/tag 로 내보낸다(주행 기록에 남는다). 표시가 남으면 컨트롤러가 짧게 한 번, 취소하면 길게 한 번 진동한다.
그때 로봇이 있던 자리는 나중에 지도를 만들 때 계산한다. 로봇을 조종하는 프로그램(joy_teleop.py)과는 따로 돌며 로봇을 움직이지 않는다.
"""
from __future__ import annotations

import json
import signal
import time

# game_controller_node 가 내는 버튼 번호 (SDL 표준 배치)
TAGS = {0: ("door", "문", "A"), 1: ("place", "지점", "B"), 2: ("object", "물체", "X")}
BTN_UNDO = 3              # Y
DEBOUNCE = 0.30           # s, 같은 버튼을 이보다 빨리 다시 누른 것은 한 번으로 본다
JOY_GAP = 1.0             # s, 컨트롤러 값이 이만큼 끊겼다 오면 눌린 상태를 새로 읽는다(끊기기 전의 값이 남아 있을 수 있다)
PULSE, LONG_PULSE = 0.25, 0.70    # s, 진동 길이


class Tagger:
    """버튼 값의 변화에서 표시와 취소를 골라낸다. ROS 와 무관한 계산이라 그대로 시험할 수 있다."""

    def __init__(self):
        self.prev = None                 # 직전 버튼 값
        self.last_t = None               # 직전 값을 받은 시각
        self.last_press = {}             # 버튼 번호 → 마지막으로 누른 시각
        self.seq = 0
        self.live = []                   # 취소되지 않은 표시의 번호

    def on_buttons(self, buttons, now):
        """새 버튼 값을 받아 이번에 생긴 일을 돌려준다: [{"seq", "kind", "label", "button"} 또는 {"seq", "kind": "undo", "undo_of"}]"""
        buttons = tuple(int(b) for b in buttons)
        stale = self.last_t is None or now - self.last_t > JOY_GAP
        prev, self.prev, self.last_t = self.prev, buttons, now
        if stale or prev is None:
            return []                    # 처음 본 값은 기준으로만 쓴다. 이미 눌려 있던 버튼은 세지 않는다
        out = []
        for i in list(TAGS) + [BTN_UNDO]:
            was = prev[i] if i < len(prev) else 0
            is_ = buttons[i] if i < len(buttons) else 0
            if not (is_ == 1 and was == 0):
                continue
            if now - self.last_press.get(i, -1e9) < DEBOUNCE:
                continue
            self.last_press[i] = now
            self.seq += 1
            if i == BTN_UNDO:
                if not self.live:
                    self.seq -= 1
                    continue             # 지울 표시가 없다
                out.append({"seq": self.seq, "kind": "undo", "undo_of": self.live.pop(), "button": "Y"})
            else:
                kind, label, name = TAGS[i]
                self.live.append(self.seq)
                out.append({"seq": self.seq, "kind": kind, "label": label, "button": name})
        return out


def main():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Joy, JoyFeedback
    from std_msgs.msg import String

    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()

    node = Node("labrunner_tags")
    log = node.get_logger()
    core = Tagger()
    pub = node.create_publisher(String, "labrunner/tag", 10)
    fb = node.create_publisher(JoyFeedback, "joy/set_feedback", 10)
    rumble = {"until": None}

    def buzz(intensity):
        m = JoyFeedback()
        m.type, m.id, m.intensity = JoyFeedback.TYPE_RUMBLE, 0, float(intensity)
        fb.publish(m)

    def on_joy(m):
        now = time.monotonic()
        for ev in core.on_buttons(m.buttons, now):
            ev["stamp"] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            pub.publish(String(data=json.dumps(ev, ensure_ascii=False)))
            if ev["kind"] == "undo":
                log.info(f"표시 {ev['undo_of']}번을 취소했습니다 (Y). 남은 표시 {len(core.live)}개")
                rumble["until"] = now + LONG_PULSE
            else:
                log.info(f"표시 {ev['seq']}번: {ev['label']} ({ev['button']}). 남은 표시 {len(core.live)}개")
                rumble["until"] = now + PULSE
            buzz(0.8)

    def tick():
        if rumble["until"] is not None and time.monotonic() >= rumble["until"]:
            rumble["until"] = None
            buzz(0.0)                    # 드라이버는 한 번 받으면 1초 동안 진동하므로 0 을 보내 끊는다

    node.create_subscription(Joy, "joy", on_joy, 10)
    node.create_timer(0.05, tick)
    log.info("표시 준비됨: A 문, B 지점, X 물체, Y 방금 것 취소")

    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.append(1))
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while not stop and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
    finally:
        try:
            if rumble["until"] is not None:
                buzz(0.0)
            log.info(f"표시 {len(core.live)}개를 남기고 끝냅니다.")
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
