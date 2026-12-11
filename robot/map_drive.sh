#!/usr/bin/env bash
# 지도용 주행 기록 (로봇에서 실행). 구동부 + 컨트롤러 조종 + 주행 데이터 기록을 로봇 안에서 따로 켜 둔다.
# SSH 나 Wi-Fi 가 끊겨도 계속 돌고, 컨트롤러는 로봇에 블루투스로 붙어 있으므로 복도에서도 몰 수 있다.
# 지도는 주행이 끝난 뒤 서버에서 이 기록으로 만든다 (서버에서:  bash ~/axct/project/labrunner/mapping/build_map.sh).
#
#   켜기:      ssh -t robot ./map_drive.sh start [이름]      이름을 안 주면 날짜_시각 (예: 1126_1430)
#   상태:      ssh robot ./map_drive.sh status
#   끄기:      ssh -t robot ./map_drive.sh stop              기록을 닫고 구동부를 끈다
#   목록:      ssh robot ./map_drive.sh list
#   화면 보기: ssh -t robot ./map_drive.sh view              구동부, 기록기, 표시 프로그램의 출력. 나올 때는 Ctrl+B 를 누른 뒤 D
#
# 조종 옵션은 이름 뒤에 붙인다. 예)  ./map_drive.sh start lab_1 --no-car slow_lin:=0.08
# 주행 중 표시: A 문, B 지점(출발·도착 등), X 물체, Y 방금 것 취소. 표시가 남으면 컨트롤러가 짧게 진동한다 (tag_buttons.py).
# 기록은 ~/labrunner_bags/이름/ 에 1분마다 파일을 나눠 남긴다 (전원이 갑자기 꺼져도 마지막 1분만 잃는다). 10분에 40 MB 쯤.
set -uo pipefail

HERE="$(dirname "$(readlink -f "$0")")"
SESSION=labrunner_map
BAGS="$HOME/labrunner_bags"
STATE="$BAGS/.current"
TOPICS=(/scan /odom /tf /tf_static /imu /joint_states /cmd_vel /joy /battery_state /sensor_state /labrunner/tag /robot_description /rosout)

running() { tmux has-session -t "$SESSION" 2> /dev/null; }
ros_env() { set +u; source "$HERE/env.sh"; set -u; }      # ROS 의 설정 파일은 set -u 아래에서 읽으면 죽는다
alive() { pgrep -f "$1" > /dev/null; }
pane() { tmux capture-pane -p -t "$SESSION:$1" -S -400 2> /dev/null; }
elapsed() {   # 초를 "3분 20초" 로
  local s=$1
  if (( s >= 60 )); then echo "$((s / 60))분 $((s % 60))초"; else echo "${s}초"; fi
}

case "${1:-}" in
  start)
    name="${2:-$(TZ=Asia/Seoul date +%m%d_%H%M)}"
    if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ ]]; then echo "이름에는 영문, 숫자, _ 와 - 만 씁니다: $name" >&2; exit 2; fi
    opts=()
    for a in "${@:3}"; do
      if [[ "$a" =~ ^(--no-car|--car|[a-z_]+:=[A-Za-z0-9_.+-]+)$ ]]; then opts+=("$a"); else echo "모르는 조종 옵션: $a" >&2; exit 2; fi
    done
    # 지도용 주행은 회전을 느리게 한다. 라이다가 1초에 10번만 돌아서, 빨리 돌면 한 바퀴 도는 사이에 그림이 찌그러진다.
    # (기본은 천천히 1.0, 빠르게 1.8 rad/s. 직접 값을 주면 그 값을 쓴다)
    for d in slow_ang:=0.6 fast_ang:=1.0; do
      if [[ " ${opts[*]:-} " != *" ${d%%:=*}:="* ]]; then opts+=("$d"); fi
    done
    if running; then
      echo "이미 기록 중입니다 ($(sed -n 1p "$STATE" 2> /dev/null)). 상태는 map_drive.sh status, 끄기는 map_drive.sh stop" >&2
      exit 1
    fi
    if alive '[r]os2 launch|[t]urtlebot3_ros'; then
      echo "구동부가 이미 켜져 있습니다. 그 터미널에서 Ctrl+C 로 끈 뒤 다시 실행하세요." >&2
      exit 1
    fi
    mkdir -p "$BAGS" || exit 1
    if [[ -e "$BAGS/$name" ]]; then echo "같은 이름의 기록이 이미 있습니다: $BAGS/$name  (다른 이름을 주세요)" >&2; exit 1; fi
    free_mb=$(df -Pm "$BAGS" | awk 'NR == 2 { print $4 }')
    if (( free_mb < 500 )); then echo "저장 공간이 모자랍니다 (${free_mb} MB 남음). 옛 기록을 서버로 옮기고 지우세요." >&2; exit 1; fi

    echo "1/3 구동부와 컨트롤러 조종을 켭니다"
    tmux new-session -d -s "$SESSION" -n drive -x 220 -y 50 \
      "bash '$HERE/bringup.sh' --joy ${opts[*]:-}; echo; echo '[구동부가 끝났습니다]'; sleep 86400"
    ok=0
    for _ in $(seq 1 45); do
      if pane drive | grep -q 'Run!'; then ok=1; break; fi
      if pane drive | grep -q '구동부가 끝났습니다'; then break; fi
      sleep 1
    done
    if (( ! ok )); then
      echo "구동부가 켜지지 않았습니다. 마지막 출력:" >&2
      pane drive | grep -v '^$' | tail -n 12 >&2
      tmux kill-session -t "$SESSION" 2> /dev/null
      exit 1
    fi

    echo "2/3 기록을 시작합니다: $BAGS/$name"
    tmux new-window -d -t "$SESSION" -n record \
      "source '$HERE/env.sh'; ros2 bag record -o '$BAGS/$name' -s mcap -d 60 --topics ${TOPICS[*]}; echo; echo '[기록기가 끝났습니다]'; sleep 86400"
    echo "3/3 버튼 표시 프로그램을 켭니다"
    tmux new-window -d -t "$SESSION" -n tags \
      "source '$HERE/env.sh'; python3 '$HERE/tag_buttons.py'; echo; echo '[표시 프로그램이 끝났습니다]'; sleep 86400"
    ok=0
    for _ in $(seq 1 20); do
      if ls "$BAGS/$name"/*.mcap > /dev/null 2>&1 && alive '[r]os2 bag record'; then ok=1; break; fi
      sleep 1
    done
    if (( ! ok )); then
      echo "기록기가 켜지지 않았습니다. 마지막 출력:" >&2
      pane record | grep -v '^$' | tail -n 12 >&2
      echo "구동부는 켜져 있습니다. 끄려면: map_drive.sh stop" >&2
      exit 1
    fi
    printf '%s\n%s\n' "$name" "$(date +%s)" > "$STATE"
    echo
    echo "기록 중입니다: $name"
    echo "  이제 SSH 를 끊어도 됩니다. 컨트롤러로 몹니다 (LB 천천히 / RB 빠르게 + 왼쪽 스틱)."
    echo "  조종 설정: ${opts[*]}  (지도가 흐려지지 않게 회전을 평소보다 느리게 했습니다)"
    echo "  표시: A 문, B 지점, X 물체, Y 방금 것 취소 (남으면 컨트롤러가 짧게 진동)"
    echo "  끝낼 때: ssh -t robot ./map_drive.sh stop        상태: ssh robot ./map_drive.sh status"
    ;;

  stop)
    if ! running; then echo "기록 중이 아닙니다."; exit 0; fi
    name="$(sed -n 1p "$STATE" 2> /dev/null)"
    echo "기록을 닫는 중..."
    tmux send-keys -t "$SESSION:record" C-c 2> /dev/null
    for _ in $(seq 1 30); do alive '[r]os2 bag record' || break; sleep 0.5; done
    tmux send-keys -t "$SESSION:tags" C-c 2> /dev/null
    echo "구동부를 끄는 중..."
    tmux send-keys -t "$SESSION:drive" C-c 2> /dev/null
    for _ in $(seq 1 40); do alive '[r]os2 launch|[t]urtlebot3_ros|[j]oy_teleop.py|[c]md_vel_watchdog.py|[g]ame_controller_node|[t]ag_buttons.py' || break; sleep 0.5; done
    tags="$(pane tags | grep -c '표시 [0-9]*번: ')"
    undone="$(pane tags | grep -c '취소했습니다')"
    tmux kill-session -t "$SESSION" 2> /dev/null
    if alive '[r]os2 bag record|[r]os2 launch|[t]urtlebot3_ros|[j]oy_teleop.py'; then
      echo "아직 남아 있는 프로그램이 있습니다:" >&2
      pgrep -af '[r]os2 bag record|[r]os2 launch|[t]urtlebot3_ros|[j]oy_teleop.py' | cut -c1-100 >&2
    fi
    : > "$STATE"
    if [[ -n "$name" && -f "$BAGS/$name/metadata.yaml" ]]; then
      ros_env
      info="$(ros2 bag info "$BAGS/$name" 2> /dev/null)"
      echo "기록을 닫았습니다: $name   ($(du -sh "$BAGS/$name" | cut -f1), 파일 $(ls "$BAGS/$name"/*.mcap 2> /dev/null | wc -l)개)"
      grep -E '^Duration' <<< "$info" | sed 's/^/  /'
      for t in /scan /odom /joy /tf /labrunner/tag; do
        c="$(grep -E "Topic: $t \|" <<< "$info" | sed -n 's/.*Count: \([0-9]*\).*/\1/p')"
        echo "  $t: ${c:-0}개"
      done
      echo "  버튼 표시: ${tags}번 누름, 그중 취소 ${undone}번"
      echo "이제 서버에서 지도를 만듭니다:  bash ~/axct/project/labrunner/mapping/build_map.sh $name"
    else
      echo "기록이 제대로 닫히지 않았습니다 ($BAGS/$name 에 metadata.yaml 이 없음). 서버에서 지도를 만들 때 복구를 시도합니다." >&2
      exit 1
    fi
    ;;

  status)
    if running; then
      name="$(sed -n 1p "$STATE" 2> /dev/null)"
      t0="$(sed -n 2p "$STATE" 2> /dev/null)"
      echo "기록 중: ${name:-?}   ($(elapsed $(( $(date +%s) - ${t0:-$(date +%s)} ))) 지남, $(du -sh "$BAGS/$name" 2> /dev/null | cut -f1), 파일 $(ls "$BAGS/$name"/*.mcap 2> /dev/null | wc -l)개)"
      for p in "구동부:[t]urtlebot3_ros" "컨트롤러 조종:[j]oy_teleop.py" "기록기:[r]os2 bag record" "버튼 표시:[t]ag_buttons.py" "속도 명령 감시:[c]md_vel_watchdog.py"; do
        if alive "${p#*:}"; then echo "  [OK] ${p%%:*}"; else echo "  [--] ${p%%:*} 꺼짐"; fi
      done
      echo "  버튼 표시 $(pane tags | grep -c '표시 [0-9]*번: ')번 누름, 취소 $(pane tags | grep -c '취소했습니다')번"
      pane drive | grep -E '\[labrunner_joy\]' | tail -n 2 | sed -E 's/^.*\[labrunner_joy\]: /  조종: /' | cut -c1-120
      ros_env
      v="$(timeout 8 ros2 topic echo --once /battery_state --field voltage 2> /dev/null | head -n 1)"
      if [[ -n "$v" ]]; then printf '  배터리 %.2f V (11.0 V 아래로 내려가면 충전)\n' "$v"; fi
    else
      echo "기록 중이 아닙니다."
    fi
    echo "남은 저장 공간: $(df -Ph "$HOME" | awk 'NR == 2 { print $4 }')"
    ;;

  list)
    if ! ls -d "$BAGS"/*/ > /dev/null 2>&1; then echo "기록이 없습니다."; exit 0; fi
    for d in "$BAGS"/*/; do
      n="$(basename "$d")"
      if [[ -f "$d/metadata.yaml" ]]; then st="닫힘"; else st="닫히지 않음"; fi
      echo "  $n   $(du -sh "$d" | cut -f1)   파일 $(ls "$d"/*.mcap 2> /dev/null | wc -l)개   $st"
    done
    echo "남은 저장 공간: $(df -Ph "$HOME" | awk 'NR == 2 { print $4 }')"
    ;;

  view)
    if ! running; then echo "기록 중이 아닙니다."; exit 0; fi
    exec tmux attach -t "$SESSION"
    ;;

  *)
    sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'
    exit 2
    ;;
esac
