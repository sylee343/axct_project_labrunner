#!/usr/bin/env bash
# 주행 기록으로 지도를 만든다 (서버에서 실행). 기록은 로봇에서 map_drive.sh 로 남긴 것이다.
#
#   bash mapping/build_map.sh                   로봇에 있는 기록 목록을 본다
#   bash mapping/build_map.sh 이름              로봇에서 기록을 가져와 지도를 만든다 (10분 주행에 4~5분)
#   bash mapping/build_map.sh 이름 --no-fetch   이미 가져온 기록으로 다시 만든다 (로봇이 꺼져 있어도 된다)
#   bash mapping/build_map.sh 이름 --rate 1     "지도 프로그램이 밀렸다"는 주의가 나왔을 때 더 느리게 틀어 다시 만든다 (기본 3배속)
#
# 결과는 labrunner/maps/이름/ 에 남는다.
#   preview.png          지도 위에 경로와 버튼 표시를 그린 그림. 먼저 이것을 본다
#   map.pgm, map.yaml    Nav2 가 읽는 지도
#   tags.json            버튼 표시: 문(자리, 방향, 폭), 지점, 물체
#   path.csv             주행 경로
#   summary.json         요약과 주의할 점
#   labels.json          (직접 만든다, 없어도 된다) 그림의 방향과 표시의 이름. 예: {"rotate_deg": 180, "names": {"P1": "1015"}}
# 가져온 기록은 mapping/bags/이름/, 중간 파일은 mapping/work/이름_시각/ 에 남는다 (다시 만들 때마다 새 폴더).
# 지도 프로그램은 이 서버 안에서만 통신한다(도메인 33). 실제 로봇에는 아무것도 보내지 않는다.
HERE="$(dirname "$(readlink -f "$0")")"
ROOT="$(dirname "$HERE")"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)

name="" fetch=1 rate=3
while (( $# )); do
  case "$1" in
    --no-fetch) fetch=0 ;;
    --rate) rate="${2:-}"; shift ;;
    -h|--help) sed -n '2,/^HERE=/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) echo "모르는 옵션: $1  (--help 로 사용법을 봅니다)" >&2; exit 2 ;;
    *) name="$1" ;;
  esac
  shift
done
if [[ -z "$name" ]]; then
  echo "로봇에 있는 기록:"
  "${SSH[@]}" robot './map_drive.sh list' 2> /dev/null || echo "  로봇에 닿지 않습니다 (로봇 전원, 노트북 터널 확인)."
  echo "서버에 가져온 기록:"
  ls -1 "$HERE/bags" 2> /dev/null | sed 's/^/  /'
  echo "지도를 만들려면:  bash mapping/build_map.sh 이름"
  exit 0
fi
if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ ]]; then echo "이름에는 영문, 숫자, _ 와 - 만 씁니다: $name" >&2; exit 2; fi
if [[ ! "$rate" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then echo "--rate 뒤에는 숫자를 적습니다 (예: --rate 1)" >&2; exit 2; fi

exec 9> "$HERE/.build.lock"
if ! flock -n 9; then echo "다른 지도 만들기가 돌고 있습니다. 끝난 뒤 다시 실행하세요." >&2; exit 1; fi

bag="$HERE/bags/$name"
if (( fetch )); then
  echo "1/4 로봇에서 기록을 가져옵니다"
  if ! "${SSH[@]}" robot true 2> /dev/null; then
    if [[ -d "$bag" ]]; then echo "  로봇에 닿지 않습니다. 전에 가져온 기록을 씁니다."
    else echo "  로봇에 닿지 않습니다 (로봇 전원, 노트북 터널 확인)." >&2; exit 1; fi
  else
    if [[ "$("${SSH[@]}" robot "sed -n 1p ~/labrunner_bags/.current 2> /dev/null")" == "$name" ]]; then
      echo "  이 기록은 아직 남기는 중입니다. 먼저 로봇에서 끝내세요:  ssh -t robot ./map_drive.sh stop" >&2
      exit 1
    fi
    if ! "${SSH[@]}" robot "test -d ~/labrunner_bags/$name"; then
      echo "  로봇에 그런 기록이 없습니다: $name" >&2
      "${SSH[@]}" robot './map_drive.sh list' >&2
      exit 1
    fi
    mkdir -p "$bag"
    rsync -a --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=15" "robot:labrunner_bags/$name/" "$bag/" || { echo "  가져오지 못했습니다." >&2; exit 1; }
    echo "  $(du -sh "$bag" | cut -f1), 파일 $(ls "$bag"/*.mcap 2> /dev/null | wc -l)개"
  fi
else
  echo "1/4 전에 가져온 기록을 씁니다"
  if [[ ! -d "$bag" ]]; then echo "  가져온 기록이 없습니다: $bag" >&2; exit 1; fi
fi

export LABRUNNER_SIM_DOMAIN=33
source "$ROOT/sim/ros_env.sh" || exit 1
work="$HERE/work/${name}_$(date +%y%m%d_%H%M%S)"
out="$ROOT/maps/$name"
mkdir -p "$work" "$out"
echo "2/4 기록을 다듬습니다"
python "$HERE/prep_bag.py" "$bag" "$work" || exit 1
echo "3/4 지도를 만듭니다"
python "$HERE/run_slam.py" "$work" --rate "$rate" || exit 1
echo "4/4 경로와 표시를 지도에 맞춥니다"
python "$HERE/post.py" "$work" "$out" || exit 1
cp "$work/drive.json" "$out/drive.json"
echo
echo "그림: $out/preview.png"
