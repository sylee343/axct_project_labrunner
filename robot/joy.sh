#!/usr/bin/env bash
# 게임 컨트롤러(엑스박스 등) 조종 켜기. 컨트롤러가 블루투스로 붙어 있는 컴퓨터에서 실행한다.
#   로봇에서:    ~/bringup.sh --joy      구동부와 함께 켠다. 조종 신호가 Wi-Fi 를 거치지 않는다.
#   노트북에서:  ~/joy.sh                컨트롤러를 노트북에 붙였을 때. 조종 신호가 Wi-Fi 로 로봇에 간다.
#   설정 바꾸기: 뒤에 이름:=값 을 붙인다.  예)  ~/joy.sh guard:=false slow_lin:=0.08
#                slow_lin, slow_ang, fast_lin, fast_ang (속도), guard (장애물 앞 자동 정지)
#   확인만 하기: --check 를 붙이면 로봇에 속도 명령을 보내지 않고, 누른 버튼과 스틱 값만 화면에 보여 준다.
#                로봇에서는  ~/bringup.sh --joy-check  (구동부를 켜지 않는다)
#   후진 조향:   후진할 때는 좌우를 자동차처럼 뒤집는다 (스틱을 민 쪽으로 로봇 뒤쪽이 간다). 이것이 기본값이다.
#                --no-car 를 붙이면 웹 콘솔과 같아진다: 스틱 왼쪽은 늘 반시계 회전이라, 후진 중에는 뒤쪽이 오른쪽으로 간다.
#                예)  ~/bringup.sh --joy --no-car     ~/joy.sh --no-car      (--car 는 기본값과 같아 붙여도 달라지지 않는다)
# 조작: LB(천천히)나 RB(빠르게)를 누른 채 왼쪽 스틱. 둘 다 떼면 정지. 끝낼 때는 Ctrl+C.
# 필요한 것: joy 꾸러미. 로봇에서는 joy_setup.sh 가 깔고, 노트북에는 이미 있다 (없으면 sudo apt install ros-jazzy-joy).
# 컨트롤러를 처음 붙일 때는 joy_pair.sh.
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PY=/usr/bin/python3
if [[ -n "${LABRUNNER_KEEP_ENV:-}" ]]; then        # bringup.sh 나 시험이 ROS 환경을 이미 맞췄다
  PY=python3
elif [[ -f "$HOME/robot_env.sh" ]]; then           # 노트북: 로봇 모드 환경
  source /opt/ros/jazzy/setup.bash
  source "$HOME/robot_env.sh" > /dev/null
else
  echo "로봇에서는  ~/bringup.sh --joy  로 켭니다." >&2
  exit 1
fi

JOY_BIN=""
IFS=: read -ra _prefixes <<< "${AMENT_PREFIX_PATH:-}"
for _d in "${_prefixes[@]}"; do
  if [[ -x "$_d/lib/joy/game_controller_node" ]]; then JOY_BIN="$_d/lib/joy/game_controller_node"; break; fi
done
if [[ -z "$JOY_BIN" ]]; then
  echo "joy 꾸러미가 없습니다. 로봇에서는 먼저  ~/labrunner/robot/joy_setup.sh  (노트북: sudo apt install ros-jazzy-joy)" >&2
  exit 1
fi

ARGS=()
for _a in "$@"; do
  if [[ "$_a" == *:=* ]]; then ARGS+=(-p "$_a"); fi
  if [[ "$_a" == --check ]]; then ARGS+=(-p "check:=true"); fi
  if [[ "$_a" == --car ]]; then ARGS+=(-p "car:=true"); fi
  if [[ "$_a" == --no-car ]]; then ARGS+=(-p "car:=false"); fi
done
if (( ${#ARGS[@]} )); then ARGS=(--ros-args "${ARGS[@]}"); fi

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT
trap 'exit 0' INT TERM HUP
# 컨트롤러 값을 /joy 로 낸다. 스틱을 움직일 때는 초당 최대 50번, 가만히 있을 때는 20번.
"$JOY_BIN" --ros-args -p deadzone:=0.05 -p autorepeat_rate:=20.0 -p coalesce_interval_ms:=20 &
PIDS+=($!)
"$PY" joy_teleop.py "${ARGS[@]}" &
PIDS+=($!)
wait -n                                            # 둘 중 하나가 끝나면 나머지도 끝낸다
