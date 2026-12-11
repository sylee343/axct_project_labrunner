#!/usr/bin/env bash
# 구조 모델(twin/sites/이름/site.json)로 Isaac Sim 용 환경을 만든다 (서버에서 실행, 1분쯤. Isaac Sim 을 켜지 않는다).
#
#   bash twin/build_site.sh corridor_1
#
# 결과는 twin/sites/이름/ 에 남는다.
#   overlay.png      지도 위에 모델을 겹쳐 그린 그림. 먼저 이것을 본다
#   site.usda        환경 (벽 높이 그대로)
#   site_cut.usda    벽을 낮게 자른 환경 (위에서 안이 보인다. 웹 화면용)
#   model.json       같은 내용의 상자 목록 (시뮬레이터가 2D 지도와 순찰 경로에 쓴다)
#   scene_graph.json 3D scene graph: 건물 → 층 → 방 → 문·지점·물체와 로봇, 그 사이의 관계 (그림은 scene_graph.png)
#   scene_graph_llm.json   언어 모델에 넣는 줄인 모양,  scene_graph.usda   같은 그래프를 적은 USD 층
#   report.json      모델이 지도, 라이다 기록과 얼마나 맞는지
# Isaac Sim 에서 돌려 보기:  bash sim/isaac/run_twin_view.sh --site corridor_1
HERE="$(dirname "$(readlink -f "$0")")"
PY="$HOME/miniconda3/envs/axct_project/bin/python"
if [[ ! -x "$PY" ]]; then echo "conda 환경 axct_project 의 python 을 찾지 못했습니다: $PY" >&2; exit 1; fi
if [[ -z "${1:-}" || "$1" == -h || "$1" == --help ]]; then sed -n '2,/^HERE=/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0; fi
exec "$PY" "$HERE/build_site.py" "$1"
