#!/usr/bin/env bash
# 트윈 실시간 화면 시험 켜기 (서버에서). Isaac Sim 을 화면 없이 켜고, 그 장면을 웹 페이지로 내보낸다. 끝낼 때는 Ctrl+C.
#
#   bash run_twin_view.sh                      GPU 0, 960x540, 30 Hz, 포트 8090
#   LABRUNNER_GPU=2 bash run_twin_view.sh      GPU 2 사용
#   bash run_twin_view.sh --width 1280 --height 720 --quality 85     크기와 화질 바꾸기
#   bash run_twin_view.sh --minutes 30         30분 뒤 스스로 끝내기 (공용 서버에 켜 둔 채 잊지 않도록)
#   bash run_twin_view.sh --stop               다른 터미널이나 백그라운드에서 켜 둔 것을 끄기 (포트를 바꿨으면 --stop --port 번호)
#
# 보는 법: 내 PC 의 터미널에서 아래를 실행해 두고, 브라우저로 http://localhost:8090 을 연다.
#   ssh -N -L 8090:localhost:8090 user@server
#
# 웹 서버는 이 서버 안(127.0.0.1)에서만 받는다. 보기와 모형 조종만 되고 실제 로봇과는 연결되어 있지 않다.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
if [[ " $* " == *" --stop "* ]]; then
  port=8090
  args=("$@")
  for i in "${!args[@]}"; do
    if [[ "${args[$i]}" == --port && -n "${args[$((i + 1))]:-}" ]]; then port="${args[$((i + 1))]}"; fi
  done
  # 그 포트를 듣고 있는 프로세스가 시뮬레이터다. Ctrl+C 와 같은 신호를 보내 깨끗이 끝내게 한다.
  pid="$(ss -ltnp 2> /dev/null | grep -E "127\.0\.0\.1:${port}[[:space:]]" | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)"
  if [[ -z "$pid" ]]; then echo "포트 $port 에 켜져 있는 시뮬레이터가 없습니다."; exit 0; fi
  if [[ "$(cat "/proc/$pid/comm" 2> /dev/null)" != python* ]]; then echo "포트 $port 를 쓰는 것은 시뮬레이터가 아닙니다 (pid $pid). 건드리지 않습니다." >&2; exit 1; fi
  kill -INT "$pid" || exit 1
  for _ in $(seq 1 30); do
    if ! kill -0 "$pid" 2> /dev/null; then echo "껐습니다."; exit 0; fi
    sleep 1
  done
  echo "30초가 지나도 끝나지 않았습니다 (pid $pid)." >&2
  exit 1
fi
source ./env.sh || exit 1
mkdir -p out
export PYTHONUNBUFFERED=1
used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$LABRUNNER_GPU" 2>/dev/null | tr -d ' ')"
if [[ "${used:-0}" =~ ^[0-9]+$ && "${used:-0}" -gt 4000 ]]; then
  echo "주의: GPU $LABRUNNER_GPU 를 다른 작업이 쓰고 있습니다(${used} MiB). 느릴 수 있습니다. 비어 있는 번호로 LABRUNNER_GPU=번호 bash run_twin_view.sh"
fi
echo "전체 로그는 out/twin_view.log 에 남습니다. 아래에는 요약만 보입니다."
python twin_view_test.py "$@" 2>&1 | tee out/twin_view.log | grep --line-buffered -E '^\[twin\]|Traceback|^[A-Za-z]*Error'
exit "${PIPESTATUS[0]}"
