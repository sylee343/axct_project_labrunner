#!/usr/bin/env bash
# 게임 컨트롤러를 이 컴퓨터(로봇 또는 노트북)에 블루투스로 등록(페어링)한다. 처음 한 번만 하면 된다. sudo 는 필요 없다.
#
#   로봇에 등록:    ssh -t robot ./labrunner/robot/joy_pair.sh
#   노트북에 등록:  ~/labrunner/robot/joy_pair.sh
#   주소를 알 때:   joy_pair.sh AA:BB:CC:DD:EE:FF
#   상태 보기:      joy_pair.sh --status
#   등록 지우기:    joy_pair.sh --remove [주소]
#
# 순서
#   1. 컨트롤러를 켠다 (Xbox 버튼).
#   2. 컨트롤러 위쪽 면의 작은 페어링 버튼을, Xbox 버튼 불빛이 빠르게 깜빡일 때까지 누르고 있는다.
#   3. 이 스크립트를 실행한다. 불빛이 깜빡임을 멈추고 계속 켜져 있으면 연결된 것이다.
# 한 번 등록하면 다음부터는 컨트롤러를 켜기만 해도 스스로 다시 붙는다.
# 컨트롤러의 페어링 버튼을 다시 누르면 컨트롤러 쪽 등록이 지워진다. 그때는 --remove 로 지우고 다시 등록한다.
set -uo pipefail

MAC_RE='^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$'
NAME_RE='xbox|controller|gamepad'
SCAN_SECS="${LABRUNNER_SCAN_SECS:-12}"
PAIR_WAIT="${LABRUNNER_PAIR_WAIT:-30}"

bt() { timeout 10 bluetoothctl "$@" 2> /dev/null; }
flag() { bt info "$1" | grep -q "$2: yes"; }                 # flag <주소> Paired|Trusted|Connected
name_of() { bt info "$1" | sed -n 's/^[[:space:]]*Name: //p' | head -1; }
yn() { if flag "$1" "$2"; then echo "예"; else echo "아니오"; fi; }
show() { echo "  $1  $(name_of "$1")   등록 $(yn "$1" Paired) · 신뢰 $(yn "$1" Trusted) · 연결 $(yn "$1" Connected)"; }
known() { bt devices | awk '$1 == "Device" { print $2 }'; }
paired() { local m; for m in $(known); do if flag "$m" Paired; then echo "$m"; fi; done; }
wait_flag() {                                                # wait_flag <주소> <항목> <초>
  local i
  for ((i = 0; i < $3 * 2; i++)); do
    if flag "$1" "$2"; then return 0; fi
    sleep 0.5
  done
  return 1
}

if ! command -v bluetoothctl > /dev/null; then
  echo "bluez 가 없습니다. 로봇에서는 먼저  ./labrunner/robot/joy_setup.sh  를 실행하세요." >&2
  exit 1
fi
if ! bt show | grep -q "Powered: yes"; then bt power on > /dev/null; sleep 1; fi
if ! bt show | grep -q "Powered: yes"; then
  echo "블루투스가 꺼져 있습니다 (bluetoothctl show 로 확인). 로봇에서는  ./labrunner/robot/joy_setup.sh --dry-run" >&2
  exit 1
fi

case "${1:-}" in
  -h|--help)
    sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'
    exit 0
    ;;
  --status)
    list=$(paired)
    if [[ -z "$list" ]]; then echo "등록된 기기가 없습니다."; exit 0; fi
    echo "등록된 기기"
    for m in $list; do show "$m"; done
    exit 0
    ;;
  --remove)
    list="${2:-}"
    if [[ -z "$list" ]]; then
      for m in $(paired); do
        if name_of "$m" | grep -qiE "$NAME_RE"; then list+="$m "; fi
      done
    fi
    if [[ -z "$list" ]]; then echo "지울 컨트롤러 등록이 없습니다."; exit 0; fi
    for m in $list; do
      if [[ ! "$m" =~ $MAC_RE ]]; then echo "주소 모양이 아닙니다: $m" >&2; exit 2; fi
      echo "지움: $m  $(name_of "$m")"
      bt remove "$m" > /dev/null
    done
    exit 0
    ;;
esac

MAC="${1:-}"
if [[ -n "$MAC" && ! "$MAC" =~ $MAC_RE ]]; then
  echo "주소 모양이 아닙니다: $MAC  (예: AA:BB:CC:DD:EE:FF, --help 로 사용법)" >&2
  exit 2
fi

if [[ -z "$MAC" ]]; then
  echo "컨트롤러를 찾는 중 (${SCAN_SECS}초). 컨트롤러의 Xbox 버튼 불빛이 빠르게 깜빡이고 있어야 합니다."
  timeout $((SCAN_SECS + 10)) bluetoothctl --timeout "$SCAN_SECS" scan on > /dev/null 2>&1
  found=()
  while read -r _ m n; do
    if [[ "$m" =~ $MAC_RE ]] && grep -qiE "$NAME_RE" <<< "$n"; then found+=("$m"); fi
  done < <(bt devices)
  if (( ${#found[@]} == 0 )); then
    echo "컨트롤러를 찾지 못했습니다. 주변에서 보인 기기:" >&2
    bt devices | sed 's/^Device /  /' | head -15 >&2
    echo "페어링 버튼을 다시 눌러 불빛이 빠르게 깜빡이게 한 뒤 다시 실행하세요." >&2
    exit 1
  fi
  if (( ${#found[@]} > 1 )); then
    echo "컨트롤러로 보이는 기기가 여러 개입니다. 주소를 붙여 다시 실행하세요 (예: joy_pair.sh ${found[0]}):"
    for m in "${found[@]}"; do show "$m"; done
    exit 1
  fi
  MAC="${found[0]}"
fi
echo "등록할 기기: $MAC  $(name_of "$MAC")"

# 등록에는 "에이전트"가 떠 있어야 해서, 명령을 하나씩 실행하지 않고 대화형 bluetoothctl 하나에 차례로 넣는다.
{
  sleep 1
  echo "agent on"
  echo "default-agent"
  echo "scan on"                       # 찾은 지 오래된 기기는 목록에서 빠지므로 잠깐 다시 찾는다
  sleep 4
  echo "scan off"
  sleep 1
  echo "pair $MAC"
  if wait_flag "$MAC" Paired "$PAIR_WAIT"; then
    echo "trust $MAC"                  # 신뢰해 두어야 다음부터 컨트롤러를 켜기만 해도 다시 붙는다
    sleep 1
    echo "connect $MAC"
    wait_flag "$MAC" Connected 15
  fi
  sleep 1
  echo "quit"
} | bluetoothctl 2>&1 \
  | sed -u 's/\x1b\[[0-9;]*[a-zA-Z]//g; s/[\x01\x02\r]//g' \
  | grep --line-buffered -iE "$MAC|pairing|failed|attempting|connection successful|not available" \
  | sed -u 's/^\[[^]]*\]#[[:space:]]*//; s/^/  /'      # 주변 기기 수십 대의 소식은 빼고 이 기기에 관한 줄만 보여 준다
echo

if ! flag "$MAC" Paired; then
  echo "등록하지 못했습니다." >&2
  echo "  - 컨트롤러 불빛이 빠르게 깜빡이는 동안(페어링 모드) 다시 실행해 보세요." >&2
  echo "  - 전에 등록한 적이 있으면 먼저 지웁니다:  joy_pair.sh --remove $MAC" >&2
  exit 1
fi
show "$MAC"
if flag "$MAC" Trusted && flag "$MAC" Connected; then
  echo "등록과 연결이 끝났습니다. 값이 제대로 들어오는지 확인:  로봇  ~/bringup.sh --joy-check   노트북  ~/joy.sh --check"
else
  echo "등록은 됐지만 지금 연결되어 있지 않습니다. 컨트롤러의 Xbox 버튼을 한 번 눌러 보고  joy_pair.sh --status  로 확인하세요." >&2
  exit 1
fi
