#!/usr/bin/env python3
"""게임 컨트롤러(엑스박스 등)로 로봇을 조종한다.

컨트롤러를 로봇에 블루투스로 붙이고 이 프로그램을 로봇 안에서 돌리면, 조종 신호가 Wi-Fi 를 거치지 않는다.
컨트롤러 값은 joy 꾸러미의 game_controller_node 가 /joy 로 내고, 이 프로그램이 그것을 /cmd_vel(TwistStamped)로 바꾼다.

조작
  LB 를 누른 채 왼쪽 스틱     천천히 (기본 0.10 m/s, 1.0 rad/s)
  RB 를 누른 채 왼쪽 스틱     빠르게 (기본 0.22 m/s, 1.8 rad/s)
  오른쪽 스틱 좌우            제자리 회전 (왼쪽 스틱 좌우와 같다)
  LB, RB 를 모두 떼면         정지

방향
  스틱을 앞으로 밀면 전진한다. 로봇의 앞은 바퀴 두 개가 달린 쪽이고, 볼 캐스터가 뒤다.
  스틱을 왼쪽으로 밀면 위에서 볼 때 반시계 방향으로 돈다 (전진 중, 제자리).
  후진할 때는 좌우를 뒤집어, 자동차처럼 스틱을 민 쪽으로 로봇 뒤쪽이 간다 (기본값. 2026-11-25 에 사용자가 써 보고 정했다).
  car:=false (joy.sh --no-car) 를 주면 웹 콘솔, 키보드 조종과 같은 규칙이 된다: 스틱 왼쪽은 늘 반시계 회전이라
  뒤로 가면서 왼쪽으로 밀면 로봇 뒤쪽이 오른쪽으로 간다.

안전 장치 (웹 콘솔과 같은 값, 같은 계산)
  - LB 나 RB 를 누르고 있는 동안만 움직인다.
  - 켠 직후와 컨트롤러가 다시 연결된 직후에는 LB, RB 를 한 번 뗀 것을 확인해야 움직인다.
  - 컨트롤러 입력이 0.5초 끊기면 감속해 선다.
  - 속도 한계 0.22 m/s, 2.84 rad/s 와 가감속 한계.
  - 장애물 앞 자동 정지: 라이다로 몸체 앞뒤 통로를 보고 35 cm 부터 감속, 약 12 cm 에서 정지 (guard:=false 로 끈다).
  - 멈춰 있을 때는 /cmd_vel 에 아무것도 내지 않는다. 웹 콘솔, Nav2 와 같이 켜 둘 수 있다(동시에 조종하지는 않는다).

한계: 블루투스가 소리 없이 끊기면(거리, 배터리) 리눅스가 끊김을 알아챌 때까지 몇 초 동안 마지막 스틱 값이
계속 들어온다. 그 사이에는 장애물 앞 자동 정지만 로봇을 세운다. 로봇 가까이에서 쓴다.

확인 모드(check:=true): 속도 명령을 내는 통로 자체를 만들지 않고, 들어오는 버튼과 스틱 값만 화면에 보여 준다.
새 컨트롤러를 처음 붙였을 때 버튼 배치와 방향이 맞는지 로봇을 움직이지 않고 본다.

실행은 joy.sh 또는 bringup.sh --joy 가 한다. 직접 실행할 때:
  python3 joy_teleop.py --ros-args -p guard:=false -p slow_lin:=0.08
"""
from __future__ import annotations

import math
import signal
import time

# ── 로봇 한계와 안전 상수 ──
MAX_LIN = 0.22            # m/s
MAX_ANG = 2.84            # rad/s
LOOP_HZ = 20.0
ACC_LIN, DEC_LIN = 0.6, 1.5      # m/s^2  (가속, 감속)
ACC_ANG, DEC_ANG = 5.0, 10.0     # rad/s^2
IDLE_ZERO_TICKS = 10      # 멈춘 뒤 0 속도를 이만큼 더 보내고 발행을 쉰다
STALE = 1.0               # s, 이보다 오래된 라이다 값은 없는 것으로 본다
JOY_TIMEOUT = 0.5         # s, 컨트롤러 입력이 이 시간 넘게 없으면 정지

LIDAR_X = -0.032
FRONT_EDGE = 0.045
REAR_EDGE = 0.105
GUARD_HALF_W = 0.12
GUARD_STOP = 0.10
GUARD_SLOW = 0.35
GUARD_MIN_SPEED = 0.02

# game_controller_node 가 내는 순서 (SDL 표준 배치. 앞과 왼쪽이 +)
AX_LEFT_X, AX_LEFT_Y, AX_RIGHT_X = 0, 1, 2
BTN_LB, BTN_RB = 9, 10
STICK_DEADZONE = 0.12
STICK_EXPONENT = 1.5
# 자동차식 후진 조향(car)에서 좌우를 뒤집기 시작하는 각도와 다 뒤집는 각도. 스틱이 옆(0도)에서 뒤(90도)로 기운 정도다.
# 옆으로만 밀 때 엄지가 조금 뒤로 쏠려도 제자리 회전 방향이 바뀌지 않도록 15도까지는 그대로 둔다.
CAR_ANGLE_LO, CAR_ANGLE_HI = 15.0, 35.0
# 버튼 번호별 이름 (엑스박스 컨트롤러 기준. View 는 왼쪽 작은 버튼, Menu 는 오른쪽 작은 버튼)
BUTTON_NAMES = ("A", "B", "X", "Y", "View", "Xbox", "Menu", "왼쪽스틱 누름", "오른쪽스틱 누름", "LB", "RB",
                "십자 위", "십자 아래", "십자 왼쪽", "십자 오른쪽")

_COS = [math.cos(math.radians(d + 0.5)) for d in range(360)]
_SIN = [math.sin(math.radians(d + 0.5)) for d in range(360)]


def clamp(v, lim):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(-lim, min(lim, v))


def ramp(cur, tgt, acc, dec, dt):
    """cur 를 tgt 쪽으로 한 걸음 옮긴다. 속도 크기가 줄 때는 dec, 늘 때는 acc 를 쓴다."""
    if cur > 0 and tgt < cur:
        return max(cur - dec * dt, max(tgt, 0.0))
    if cur < 0 and tgt > cur:
        return min(cur + dec * dt, min(tgt, 0.0))
    if tgt > cur:
        return min(cur + acc * dt, tgt)
    if tgt < cur:
        return max(cur - acc * dt, tgt)
    return cur


def bin_scan(angle_min, angle_inc, ranges, rmin=0.10, rmax=12.0):
    """LaserScan 을 1도 칸 360개로 줄인다. 칸마다 가장 가까운 거리(m), 값이 없으면 0."""
    bins = [0.0] * 360
    for i, r in enumerate(ranges):
        if not (rmin <= r <= rmax):       # NaN, inf, 0 은 여기서 걸러진다
            continue
        d = int(math.floor(math.degrees(angle_min + i * angle_inc))) % 360
        if bins[d] == 0.0 or r < bins[d]:
            bins[d] = r
    return bins


def clearances(bins):
    """몸체 앞 끝과 뒤 끝에서 통로 안 가장 가까운 장애물까지의 거리. 없으면 None."""
    front = rear = None
    for d in range(360):
        r = bins[d]
        if r <= 0.0:
            continue
        y = r * _SIN[d]
        if y > GUARD_HALF_W or y < -GUARD_HALF_W:
            continue
        x = r * _COS[d] + LIDAR_X
        if x > FRONT_EDGE:
            c = x - FRONT_EDGE
            if front is None or c < front:
                front = c
        elif x < -REAR_EDGE:
            c = -x - REAR_EDGE
            if rear is None or c < rear:
                rear = c
    return front, rear


def guard_cap(c):
    """여유 거리 c 에서 허용하는 최대 속도(m/s). 멀면 MAX_LIN, 가까워질수록 줄고, 아주 가까우면 0."""
    if c is None or c >= GUARD_SLOW:
        return MAX_LIN
    if c <= GUARD_STOP:
        return 0.0
    cap = MAX_LIN * (c - GUARD_STOP) / (GUARD_SLOW - GUARD_STOP)
    return cap if cap >= GUARD_MIN_SPEED else 0.0


def curve(a):
    """스틱 값(-1~1)을 조종량으로. 가운데 근처는 둔하게, 끝으로 갈수록 민감하게 (웹 조이스틱과 같은 곡선)."""
    a = clamp(a, 1.0)
    m = abs(a)
    if m < STICK_DEADZONE:
        return 0.0
    return math.copysign(((m - STICK_DEADZONE) / (1.0 - STICK_DEADZONE)) ** STICK_EXPONENT, a)


def reverse_steer(back, turn):
    """자동차식 후진 조향에서 회전량에 곱할 값 (+1 ~ -1).

    back 은 스틱을 뒤로 당긴 정도(0~1, 전진이면 0 이하), turn 은 회전 조종량(-1~1)이다.
    전진이나 제자리 회전이면 +1 (그대로), 뒤로 당긴 쪽이 크면 -1 (좌우를 뒤집어 스틱을 민 쪽으로 로봇 뒤쪽이 간다).
    그 사이에서는 0 을 지나며 이어지므로 회전 방향이 갑자기 바뀌지 않는다.
    """
    if back <= 0.0:
        return 1.0
    a = math.degrees(math.atan2(back, abs(turn)))
    if a <= CAR_ANGLE_LO:
        return 1.0
    if a >= CAR_ANGLE_HI:
        return -1.0
    return 1.0 - 2.0 * (a - CAR_ANGLE_LO) / (CAR_ANGLE_HI - CAR_ANGLE_LO)


def layout_ok(axes, buttons):
    """조종에 쓰는 축과 버튼 번호가 들어온 값 안에 있는가."""
    return len(axes) > max(AX_LEFT_X, AX_LEFT_Y, AX_RIGHT_X) and len(buttons) > max(BTN_LB, BTN_RB)


def describe(axes, buttons):
    """확인 모드에서 보여 줄 입력 한 줄. 스틱 값은 0.1 단위로 줄여, 손떨림에 줄이 계속 바뀌지 않게 한다."""
    held = [BUTTON_NAMES[i] if i < len(BUTTON_NAMES) else f"{i}번" for i, b in enumerate(buttons) if b == 1]

    def ax(i):
        return (round(clamp(axes[i], 1.0), 1) + 0.0) if i < len(axes) else 0.0      # + 0.0 은 -0.0 을 0.0 으로

    return (f"누른 버튼: {', '.join(held) if held else '없음'}"
            f" | 왼쪽 스틱 앞뒤 {ax(AX_LEFT_Y):+.1f} 좌우 {ax(AX_LEFT_X):+.1f}"
            f" | 오른쪽 스틱 좌우 {ax(AX_RIGHT_X):+.1f}")


class JoyTeleop:
    """컨트롤러 상태를 받아 내보낼 속도를 정한다. ROS 와 무관한 계산이라 그대로 시험할 수 있다.

    state 는 지금 상태를 나타낸다: "wait"(컨트롤러 입력 없음), "locked"(LB, RB 를 한 번 떼야 함),
    "idle"(대기), "slow", "fast".
    """

    def __init__(self, slow=(0.10, 1.0), fast=(0.22, 1.8), guard=True, joy_timeout=JOY_TIMEOUT, car=True):
        self.slow = (abs(clamp(slow[0], MAX_LIN)), abs(clamp(slow[1], MAX_ANG)))
        self.fast = (abs(clamp(fast[0], MAX_LIN)), abs(clamp(fast[1], MAX_ANG)))
        self.guard = bool(guard)
        self.car = bool(car)                    # 후진할 때 좌우를 자동차처럼 뒤집는다 (기본값)
        self.joy_timeout = float(joy_timeout)
        self.axes = ()
        self.buttons = ()
        self.joy_t = None                       # 마지막으로 컨트롤러 값을 받은 시각
        self.locked = True                      # LB, RB 가 떼어진 것을 한 번 봐야 풀린다
        self.clear = (None, None)               # 앞, 뒤 여유 거리 (마지막 라이다 값 기준)
        self.scan_t = None
        self.out = (0.0, 0.0)
        self.target = (0.0, 0.0)                # 가감속을 걸기 전의 목표 속도
        self.zero_ticks = IDLE_ZERO_TICKS       # 처음에는 쉬는 상태(아무것도 보내지 않음)
        self.blocked = ""                       # "", "slow-front", "front", "slow-rear", "rear"
        self.scan_ok = False
        self.state = "wait"

    def _held(self, i):
        return i < len(self.buttons) and self.buttons[i] == 1

    def _axis(self, i):
        return clamp(self.axes[i], 1.0) if i < len(self.axes) else 0.0

    def on_joy(self, axes, buttons, now):
        self.axes, self.buttons, self.joy_t = tuple(axes), tuple(buttons), now
        if self.locked and not self._held(BTN_LB) and not self._held(BTN_RB):
            self.locked = False

    def on_scan(self, bins, now):
        self.clear, self.scan_t = clearances(bins), now

    def step(self, now, dt):
        """한 주기 계산. (보낼지, 선속도, 각속도)를 돌려준다."""
        fresh = self.joy_t is not None and (now - self.joy_t) <= self.joy_timeout
        if not fresh:
            # 끊겼다가 다시 붙으면 버튼 값이 끊기기 전 그대로 남아 있을 수 있다(joy 3.3.0). 그래서 다시 잠근다.
            self.locked = True
        mode = None
        if fresh and not self.locked:
            if self._held(BTN_RB):
                mode = self.fast
            elif self._held(BTN_LB):
                mode = self.slow
        if mode is None:
            v = w = 0.0
            self.state = "wait" if not fresh else "locked" if self.locked else "idle"
        else:
            drive = curve(self._axis(AX_LEFT_Y))
            turn = clamp(curve(self._axis(AX_LEFT_X)) + curve(self._axis(AX_RIGHT_X)), 1.0)
            if self.car:
                # 장애물 때문에 후진이 막혀도 스틱이 뒤를 향하면 뒤집은 채로 둔다(막히는 순간 회전이 바뀌지 않게)
                turn *= reverse_steer(-drive, turn)
            v = drive * mode[0]
            w = turn * mode[1]
            self.state = "fast" if mode is self.fast else "slow"

        self.scan_ok = self.scan_t is not None and (now - self.scan_t) < STALE
        self.blocked = ""
        if self.guard and self.scan_ok:
            cf, cr = self.clear
            if v > 0.0:
                cap = guard_cap(cf)
                if v > cap:
                    v = cap
                    self.blocked = "front" if cap == 0.0 else "slow-front"
            elif v < 0.0:
                cap = guard_cap(cr)
                if -v > cap:
                    v = -cap
                    self.blocked = "rear" if cap == 0.0 else "slow-rear"

        self.target = (v, w)
        ov = ramp(self.out[0], v, ACC_LIN, DEC_LIN, dt)
        ow = ramp(self.out[1], w, ACC_ANG, DEC_ANG, dt)
        self.out = (ov, ow)
        if abs(ov) > 1e-4 or abs(ow) > 1e-4:
            self.zero_ticks = 0
            return True, ov, ow
        self.out = (0.0, 0.0)
        if self.zero_ticks < IDLE_ZERO_TICKS:
            self.zero_ticks += 1
            return True, 0.0, 0.0
        return False, 0.0, 0.0                  # 쉬는 동안은 발행하지 않는다(다른 발행자와 충돌 방지)

    @property
    def active(self):
        """아직 0 이 아닌 속도를 내고 있거나, 멈춘 뒤 0 을 보내는 중인가."""
        return self.out != (0.0, 0.0) or self.zero_ticks < IDLE_ZERO_TICKS


STATE_TEXT = {
    "wait": "컨트롤러 입력이 없습니다. 컨트롤러를 켜고 연결을 확인하세요.",
    "locked": "컨트롤러 연결됨. LB 와 RB 를 한 번 뗐다가 다시 누르면 조종됩니다.",
    "idle": "컨트롤러 준비됨. LB(천천히)나 RB(빠르게)를 누른 채 왼쪽 스틱으로 조종합니다.",
    "slow": "조종 중 (천천히)",
    "fast": "조종 중 (빠르게)",
}
DRIVING = ("idle", "slow", "fast")              # 이 안에서 오가는 것은 로그에 적지 않는다


def motion_words(v, w):
    """속도 명령을 말로 옮긴다. 후진할 때는 로봇 뒤쪽이 어느 쪽으로 가는지로 적는다(회전 방향만 적으면 헷갈린다)."""
    left, right = w > 0.005, w < -0.005
    if v > 0.005:
        return "전진" + ("하며 왼쪽으로" if left else "하며 오른쪽으로" if right else "")
    if v < -0.005:
        return "후진" + ("하며 뒤가 오른쪽으로" if left else "하며 뒤가 왼쪽으로" if right else "")
    return "제자리에서 왼쪽으로 회전(반시계)" if left else "제자리에서 오른쪽으로 회전(시계)" if right else "제자리"


def would_send(core):
    """확인 모드에서 보여 줄 말: 지금 입력이면 로봇에 무엇을 보냈을지."""
    if core.state in ("slow", "fast"):
        v, w = core.target
        note = " (장애물 때문에 줄임)" if core.blocked else ""
        return (f"{'천천히' if core.state == 'slow' else '빠르게'}: 선속도 {v + 0.0:+.2f} m/s, "
                f"각속도 {w + 0.0:+.2f} rad/s = {motion_words(v, w)}{note}")
    return {"wait": "입력 없음", "locked": "잠김 (LB, RB 를 한 번 떼야 풀림)", "idle": "정지"}[core.state]


def main():
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Joy, LaserScan

    try:  # Ctrl+C 처리는 이 프로그램이 직접 한다(끝내기 전에 0 속도를 보내야 하므로)
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()

    node = Node("labrunner_joy")
    p = lambda name, default: node.declare_parameter(name, default).value
    core = JoyTeleop(slow=(p("slow_lin", 0.10), p("slow_ang", 1.0)),
                     fast=(p("fast_lin", 0.22), p("fast_ang", 1.8)),
                     guard=p("guard", True), joy_timeout=p("joy_timeout", JOY_TIMEOUT), car=p("car", True))
    check = bool(p("check", False))
    # 확인 모드에서는 속도 명령을 내는 통로를 아예 만들지 않는다. 그래서 무슨 일이 있어도 로봇은 움직이지 않는다.
    pub = None if check else node.create_publisher(TwistStamped, "cmd_vel", 10)
    log = node.get_logger()
    seen = {"state": None, "blocked": "", "scan_warn": -1e9, "layout": None, "line": None, "line_t": -1e9}

    def send(v, w):
        if pub is None:
            return
        m = TwistStamped()
        m.header.stamp = node.get_clock().now().to_msg()
        m.twist.linear.x = float(v)
        m.twist.angular.z = float(w)
        pub.publish(m)

    def on_joy(m):
        core.on_joy(m.axes, m.buttons, time.monotonic())
        layout = (len(m.axes), len(m.buttons))
        if layout != seen["layout"]:
            seen["layout"] = layout
            if not layout_ok(m.axes, m.buttons):
                log.warning(f"컨트롤러 값의 배치가 예상과 다릅니다 (축 {layout[0]}개, 버튼 {layout[1]}개). 조종되지 않습니다.")
            elif check:
                log.info(f"컨트롤러 값이 들어옵니다 (축 {layout[0]}개, 버튼 {layout[1]}개).")

    def on_scan(m):
        core.on_scan(bin_scan(m.angle_min, m.angle_increment, m.ranges, max(m.range_min, 0.05)), time.monotonic())

    last = [time.monotonic()]

    def tick():
        now = time.monotonic()
        dt = min(now - last[0], 0.2)
        last[0] = now
        do_send, v, w = core.step(now, dt)
        if do_send:
            send(v, w)
        if core.state != seen["state"]:
            old, seen["state"] = seen["state"], core.state
            if core.state == "wait" and old in ("slow", "fast"):
                log.warning("컨트롤러 입력이 끊겨 로봇을 세웁니다.")
            if not (old in DRIVING and core.state in DRIVING):
                log.info(STATE_TEXT[core.state])
        if core.blocked != seen["blocked"]:
            if core.blocked == "front":
                log.warning("앞에 장애물이 있어 전진을 막았습니다.")
            elif core.blocked == "rear":
                log.warning("뒤에 장애물이 있어 후진을 막았습니다.")
            seen["blocked"] = core.blocked
        if core.guard and not core.scan_ok and core.state in ("slow", "fast") and now - seen["scan_warn"] > 10.0:
            seen["scan_warn"] = now
            if not check:
                log.warning("라이다 값이 없어 장애물 앞 자동 정지가 동작하지 않습니다.")
        if check and core.state != "wait":
            line = f"{describe(core.axes, core.buttons)}  →  {would_send(core)}"
            if line != seen["line"] and now - seen["line_t"] >= 0.2:     # 바뀔 때만, 1초에 5줄까지
                seen["line"], seen["line_t"] = line, now
                log.info(line)

    node.create_subscription(Joy, "joy", on_joy, 10)
    node.create_subscription(LaserScan, "scan", on_scan, qos_profile_sensor_data)
    node.create_timer(1.0 / LOOP_HZ, tick)
    log.info(f"컨트롤러 {'확인 모드' if check else '조종 시작'}: 천천히 {core.slow[0]:.2f} m/s, 빠르게 {core.fast[0]:.2f} m/s, "
             f"장애물 앞 자동 정지 {'켬' if core.guard else '끔'}, "
             f"후진할 때 좌우 {'자동차식(스틱을 민 쪽으로 뒤가 간다)' if core.car else '웹 콘솔식(스틱 왼쪽은 늘 반시계 회전)'}")
    if check:
        log.info("로봇에 속도 명령을 보내지 않습니다. 버튼과 스틱을 움직여 값을 확인하세요 (앞과 왼쪽이 +). 끝낼 때는 Ctrl+C.")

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
            if core.active:                     # 움직이던 중에 끝나면 0 속도를 보내고 나간다
                for _ in range(3):
                    send(0.0, 0.0)
                time.sleep(0.05)
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
