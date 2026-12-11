#!/usr/bin/env bash
# 로봇에서 한 번만: 게임 컨트롤러(블루투스) 조종에 필요한 것을 깐다. 도중에 sudo 비밀번호를 묻는다.
#
#   설치:             ssh -t robot ./labrunner/robot/joy_setup.sh
#   미리 보기:        ssh robot ./labrunner/robot/joy_setup.sh --dry-run      아무것도 바꾸지 않고 상태와 할 일만 보여 준다
#   페어링이 안 되면: ssh -t robot ./labrunner/robot/joy_setup.sh --fix-pairing
#   그것을 되돌리기:  ssh -t robot ./labrunner/robot/joy_setup.sh --undo-fix
#
# 까는 것: bluez (블루투스 관리 프로그램), ros-jazzy-joy (컨트롤러 값을 ROS 로 내는 드라이버). 합쳐 250 MB 쯤.
#
# 커널과 펌웨어는 건드리지 않는다. 이 로봇의 Wi-Fi 동글 드라이버(rtl8852cu)는 지금 커널에 맞춰 따로 만들어 넣은
# 것이라, 커널이 바뀌면 Wi-Fi 가 안 잡혀 로봇에 접속하지 못하게 될 수 있다. 그래서 설치 목록에 linux- 로 시작하는
# 꾸러미가 끼거나 지워지는 꾸러미가 있으면 설치하지 않고 멈춘다. 같은 이유로 이 로봇에서 sudo apt upgrade 는 하지 않는다.
#
# --fix-pairing: 컨트롤러가 등록은 되는데 불이 계속 깜빡이거나, 붙었다 끊기기를 되풀이할 때만 쓴다.
#   엑스박스 컨트롤러용 리눅스 드라이버(xpadneo) 문서가 "라즈베리파이 내장 블루투스에서 보고된" 이 증상에 권하는
#   설정 6줄을 /etc/bluetooth/main.conf 에 넣고 블루투스를 다시 켠다. 원래 파일은 main.conf.labrunner-backup 으로 남긴다.
#   넣은 뒤에는 등록을 지우고 다시 한다:  joy_pair.sh --remove  →  joy_pair.sh
set -uo pipefail

PKGS=(bluez ros-jazzy-joy)
CONF=/etc/bluetooth/main.conf
BACKUP="$CONF.labrunner-backup"
MODE=install
TEST_CONF=""
while (( $# )); do
  case "$1" in
    --dry-run) MODE=dry ;;
    --fix-pairing) MODE=fix ;;
    --undo-fix) MODE=undo ;;
    --conf) TEST_CONF="${2:-}"; shift ;;          # 시험용: 이 파일을 고친다 (sudo 도, 블루투스 재시작도 없이)
    -h|--help) sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "모르는 옵션: $1  (--help 로 사용법을 봅니다)" >&2; exit 2 ;;
  esac
  shift
done

mark() { printf '  [%s] %s\n' "$1" "$2"; }

powered() { command -v bluetoothctl > /dev/null && timeout 5 bluetoothctl show 2> /dev/null | grep -q "Powered: yes"; }

status() {   # 준비 상태를 한 줄씩. 모두 되어 있으면 0
  local bad=0
  if [[ -e /sys/class/bluetooth/hci0 ]]; then mark OK "블루투스 칩이 보인다 (hci0)"
  else mark -- "블루투스 칩이 보이지 않는다 (hci0 없음)"; bad=1; fi
  if [[ -e /dev/uhid ]] || modinfo uhid > /dev/null 2>&1; then mark OK "uhid 모듈이 있다 (최신 펌웨어의 컨트롤러에 필요)"
  else mark -- "uhid 모듈이 없다 (최신 펌웨어의 컨트롤러를 쓸 수 없다)"; bad=1; fi
  if command -v bluetoothctl > /dev/null; then mark OK "bluez 설치됨"
  else mark -- "bluez 가 아직 없다"; bad=1; fi
  if systemctl is-active --quiet bluetooth 2> /dev/null; then mark OK "블루투스 서비스가 켜져 있다"
  else mark -- "블루투스 서비스가 꺼져 있다"; bad=1; fi
  if powered; then mark OK "블루투스 전원이 켜져 있다"
  else mark -- "블루투스 전원이 꺼져 있다"; bad=1; fi
  if [[ -x /opt/ros/jazzy/lib/joy/game_controller_node ]]; then mark OK "ros-jazzy-joy 설치됨"
  else mark -- "ros-jazzy-joy 가 아직 없다"; bad=1; fi
  if id -nG | tr ' ' '\n' | grep -qx input; then mark OK "컨트롤러 값을 읽을 권한이 있다 (사용자 $(id -un), input 그룹)"
  else mark -- "컨트롤러 값을 읽을 권한이 없다 (사용자 $(id -un) 가 input 그룹에 없음)"; bad=1; fi
  return $bad
}

plan() {     # 설치될 것을 모의 실행으로 보여 준다. 커널이 끼거나 지워지는 것이 있으면 1
  local sim n kern remv
  if ! sim=$(LC_ALL=C apt-get -s install --no-install-recommends "${PKGS[@]}" 2>&1); then
    echo "$sim" | tail -5 >&2
    echo "설치 목록을 만들지 못했습니다." >&2
    return 1
  fi
  n=$(grep -c '^Inst ' <<< "$sim")
  kern=$(grep -E '^(Inst|Remv) linux-' <<< "$sim")
  remv=$(grep '^Remv ' <<< "$sim")
  if [[ "$n" == 0 ]]; then echo "  새로 설치할 것이 없습니다 (이미 설치됨)."; else echo "  설치하거나 버전을 올릴 꾸러미: ${n}개"; fi
  grep '^Inst ' <<< "$sim" | awk '$3 ~ /^\[/ { gsub(/[\[\]()]/, "", $3); gsub(/[\[\]()]/, "", $4); print "    버전을 올림: " $2 "  " $3 " -> " $4 }'
  if [[ -n "$kern" ]]; then
    echo "커널이나 펌웨어 꾸러미가 목록에 있습니다. 설치하지 않고 멈춥니다:" >&2
    echo "$kern" >&2
    return 1
  fi
  if [[ -n "$remv" ]]; then
    echo "지워지는 꾸러미가 있습니다. 설치하지 않고 멈춥니다:" >&2
    echo "$remv" >&2
    return 1
  fi
}

edited_conf() {   # $1 의 내용에 권장 설정을 넣은 결과를 표준 출력으로. 바꾼 항목은 표준 오류로 알린다.
  python3 - "$1" << 'PY'
import re
import sys

WANT = [("General", "Privacy", "device"), ("General", "JustWorksRepairing", "confirm"),
        ("LE", "MinConnectionInterval", "7"), ("LE", "MaxConnectionInterval", "9"),
        ("LE", "ConnectionLatency", "0"), ("LE", "ConnectionSupervisionTimeout", "200")]
lines = open(sys.argv[1], encoding="utf-8").read().rstrip("\n").split("\n")


def header(name):
    for i, line in enumerate(lines):
        if line.strip() == f"[{name}]":
            return i
    lines.extend(["", f"[{name}]"])
    return len(lines) - 1


for sec, key, val in WANT:
    h = header(sec)
    end = next((j for j in range(h + 1, len(lines)) if re.match(r"\s*\[.+\]\s*$", lines[j])), len(lines))
    found = [j for j in range(h + 1, end) if re.match(r"\s*" + re.escape(key) + r"\s*=", lines[j])]
    new = f"{key} = {val}"
    if not found:
        lines.insert(h + 1, new)
        print(f"  넣음: [{sec}] {new}", file=sys.stderr)
        continue
    for j in reversed(found[1:]):                 # 같은 항목이 여러 번 있으면 하나만 남긴다
        del lines[j]
    if lines[found[0]].split("=", 1)[1].strip() != val:
        print(f"  바꿈: [{sec}] {lines[found[0]].strip()}  ->  {new}", file=sys.stderr)
        lines[found[0]] = new
print("\n".join(lines))
PY
}

case "$MODE" in
  dry)
    echo "지금 상태"
    status
    echo "설치하면 (지금 가진 꾸러미 목록 기준. 실제 설치 때는 목록을 새로 받는다)"
    plan || exit 1
    ;;

  install)
    echo "1/4 꾸러미 목록 새로 받기 (sudo 비밀번호를 묻습니다)"
    sudo apt-get update || echo "  일부 목록을 받지 못했습니다. 그대로 계속합니다." >&2
    echo "2/4 설치할 것 확인"
    plan || exit 1
    echo "3/4 설치"
    # NEEDRESTART_SUSPEND: 설치 뒤에 다른 서비스(Tailscale, SSH 등)를 자동으로 다시 켜는 것을 막는다
    sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1 \
      apt-get install -y --no-install-recommends "${PKGS[@]}" || { echo "설치에 실패했습니다." >&2; exit 1; }
    echo "4/4 블루투스 켜기"
    sudo systemctl enable --now bluetooth || { echo "블루투스 서비스를 켜지 못했습니다." >&2; exit 1; }
    for _ in 1 2 3 4 5 6; do
      powered && break
      timeout 5 bluetoothctl power on > /dev/null 2>&1
      sleep 1
    done
    echo
    echo "상태"
    if status; then
      echo "준비가 끝났습니다. 컨트롤러를 가져오면:  ./labrunner/robot/joy_pair.sh"
    else
      echo "아직 안 된 항목이 있습니다 ([--] 표시)." >&2
      exit 1
    fi
    ;;

  fix)
    target="${TEST_CONF:-$CONF}"
    if [[ ! -r "$target" ]]; then echo "$target 이 없습니다. 먼저 설치(옵션 없이 실행)를 하세요." >&2; exit 1; fi
    echo "블루투스 설정에 넣을 것 ($target)"
    new=$(edited_conf "$target") || { echo "설정 파일을 읽지 못했습니다." >&2; exit 1; }
    if [[ "$new" == "$(cat "$target")" ]]; then
      echo "  이미 들어 있습니다. 바꿀 것이 없습니다."
      exit 0
    fi
    if [[ -n "$TEST_CONF" ]]; then
      printf '%s\n' "$new" > "$TEST_CONF"
      exit 0
    fi
    if [[ ! -e "$BACKUP" ]]; then sudo cp -p "$CONF" "$BACKUP" || exit 1; fi
    printf '%s\n' "$new" | sudo tee "$CONF" > /dev/null || exit 1
    sudo systemctl restart bluetooth || exit 1
    sleep 2
    if powered; then echo "블루투스를 다시 켰습니다."; else echo "블루투스 전원이 꺼져 있습니다:  bluetoothctl power on" >&2; fi
    echo "이제 등록을 지우고 다시 하세요:  ./labrunner/robot/joy_pair.sh --remove  그다음  ./labrunner/robot/joy_pair.sh"
    echo "원래대로 되돌리려면:  ./labrunner/robot/joy_setup.sh --undo-fix"
    ;;

  undo)
    if [[ ! -e "$BACKUP" ]]; then echo "보관해 둔 원래 설정($BACKUP)이 없습니다. 되돌릴 것이 없습니다."; exit 0; fi
    sudo cp -p "$BACKUP" "$CONF" || exit 1
    sudo systemctl restart bluetooth || exit 1
    echo "블루투스 설정을 원래대로 되돌렸습니다."
    ;;
esac
