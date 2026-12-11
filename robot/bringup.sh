#!/usr/bin/env bash
# 로봇에서 실행: 속도 명령 감시 + TurtleBot3 구동부(bringup)
#   로봇에서:    ~/bringup.sh
#   노트북에서:  ssh -t robot ./bringup.sh
#   컨트롤러:    뒤에 --joy 를 붙이면 로봇에 붙인 게임 컨트롤러 조종도 함께 켠다 (joy.sh 참고)
#   확인만:      --joy-check 는 구동부를 켜지 않고 컨트롤러의 버튼과 스틱 값만 화면에 보여 준다 (로봇은 움직이지 않는다)
#   후진 조향:   컨트롤러는 후진할 때 좌우를 자동차처럼 뒤집는다(기본값). --no-car 를 붙이면 웹 콘솔과 같아진다 (joy.sh 참고)
# 감시 프로그램은 0 이 아닌 속도 명령이 0.6초 넘게 끊기면 로봇을 세운다.
# 노트북이나 Wi-Fi 가 끊겼을 때 로봇이 마지막 속도로 계속 달리는 것을 막는다. 끝낼 때는 Ctrl+C.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
source ./env.sh || exit 1
if [[ " $* " == *" --joy-check "* ]]; then
  LABRUNNER_KEEP_ENV=1 exec bash joy.sh --check "$@"
fi
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT
python3 cmd_vel_watchdog.py &
PIDS+=($!)
if [[ " $* " == *" --joy "* ]]; then
  LABRUNNER_KEEP_ENV=1 bash joy.sh "$@" &
  PIDS+=($!)
fi
ros2 launch turtlebot3_bringup robot.launch.py
