#!/usr/bin/env bash
# 심부름 콘솔 켜기 (서버에서 실행): 말 한마디를 로봇에게 시키고 지도 위에서 지켜보는 웹 페이지.
#
#   bash web/mission.sh            시뮬레이션과 시험(시뮬레이터 속 로봇)만 시킬 수 있다
#   bash web/mission.sh --real     실제 로봇에게도 시킬 수 있다 (로봇이 움직인다)
#   bash web/mission.sh --port 8095 --new-key
#
# 켜면 주소가 나온다. 내 PC 에서 그 포트를 서버로 이은 뒤(ssh -N -L 8095:localhost:8095 user@server) 브라우저로 연다.
# 끝낼 때는 Ctrl+C. 설명은 web/mission_web.py 의 머리말.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
exec "$HOME/miniconda3/envs/axct_project/bin/python" -u web/mission_web.py "$@"
