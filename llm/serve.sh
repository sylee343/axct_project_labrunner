#!/usr/bin/env bash
# 언어 모델 서버(vLLM) 켜기와 끄기 (서버에서 실행).
#
#   bash llm/serve.sh start              기본 모델을 켠다 (모델을 읽는 데 1~5분)
#   bash llm/serve.sh start gemma4-31b   다른 모델을 켠다
#   bash llm/serve.sh status             켜져 있는지, 어느 GPU 를 얼마나 쓰는지
#   bash llm/serve.sh stop               끈다
#   bash llm/serve.sh list               켤 수 있는 모델 목록 (llm/models.json)
#   LABRUNNER_LLM_GPUS=2,3 bash llm/serve.sh start      GPU 를 직접 정한다 (안 주면 비어 있는 것 가운데 번호가 큰 것)
#   LABRUNNER_LLM_HOST=user@gpu-server bash llm/serve.sh start [모델]
#                                        다른 서버의 GPU 로 돌린다 (이 서버의 GPU 가 차 있을 때). 주소와 쓰는 법은 같다:
#                                        이 서버의 같은 포트로 SSH 터널이 생긴다. stop 과 status 는 알아서 그 서버를 따라간다.
#                                        그 서버에도 같은 conda 환경과 모델이 있어야 한다. SSH 포트는 LABRUNNER_LLM_SSH_PORT (기본 22)
#
# 주소는 http://127.0.0.1:8000/v1 (OpenAI 방식). 이 서버 안에서만 받고 열쇠가 있어야 한다 (~/.config/labrunner/llm_api_key).
# 켠 뒤 확인:  python3 llm/check.py
SELF="$(readlink -f "$0")"
cd "$(dirname "$SELF")" || exit 1
if [[ -z "${1:-}" || "$1" == -h || "$1" == --help ]]; then sed -n '2,/^SELF=/p' "$SELF" | sed '$d; s/^# \{0,1\}//'; exit 0; fi
exec python3 serve.py "$@"
