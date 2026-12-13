# LabRunner

GitHub: [github.com/sylee343/axct_project_labrunner](https://github.com/sylee343/axct_project_labrunner)

연구실의 두 방(1015호, 1014호) 사이에서 물건을 나르는 TurtleBot3 Burger 심부름 로봇입니다.
"1014호에 물건을 가져다 두고 와" 같은 명령을 LLM이 3D scene graph를 보고 작업 계획으로 바꾸고,
주행 중 2D 라이다로 감지한 장애물을 scene graph에 반영해 경로를 다시 계획합니다.
Isaac Sim으로 만든 디지털 트윈에서 먼저 실험한 뒤 같은 프로그램으로 실제 로봇을 주행했습니다.

2026년 2학기 AX Cognitive Twin Systems 프로젝트입니다.

![실제 주행과 트윈 화면](docs/demo.jpg)

## 구조

![구조](docs/architecture.png)

| 폴더 | 내용 |
|---|---|
| `exp/` | 실행기, 장애물 인지, scene graph 갱신, 위치 추정, 실험 스크립트 |
| `llm/` | LLM 계획기, vLLM 서버 설정 |
| `twin/` | SLAM 지도에서 Isaac Sim 환경(USD)과 scene graph 생성 |
| `sim/` | Isaac Sim 실행 (headless, 웹 브라우저로 화면 확인) |
| `mapping/`, `maps/` | 주행 기록으로 지도 생성 (slam_toolbox), 생성한 지도 |
| `robot/` | 로봇에서 실행하는 스크립트 (구동, 컨트롤러 조종, 주행 기록) |
| `web/` | 명령 입력과 모니터링용 웹 콘솔 |

장애물을 만나면 scene graph에 장애물, 막힌 경로, 우회로가 추가되고 LLM이 이를 보고 경로를 수정합니다.

![scene graph의 변화](docs/scene_graph_update.png)

## 환경

- 서버: Isaac Sim 6.0.1, vLLM 0.34, Gemma 4 31B (4비트 QAT), RTX A6000 / RTX 6000 Ada
- 노트북: ROS 2 Jazzy (서버와 로봇 사이 중계)
- 로봇: TurtleBot3 Burger, LDS-03

스크립트에 적힌 conda 환경 이름(`axct_project`, `labrunner_llm`, `labrunner_ros`)과
SSH 호스트 이름(`laptop`, `robot`)은 실험한 환경 기준입니다.

## 실행

```bash
# LLM 서버와 Isaac Sim
bash llm/serve.sh start gemma4-31b-qat-fast
python3 exp/warm_llm.py
bash sim/isaac/run_twin_view.sh --site corridor_1 --exp --port 8091

# 시뮬레이션: 복도에 수레를 놓고 왕복
export LABRUNNER_REPAIR_FORMAT=lean LABRUNNER_REPAIR_VIEW=compact
python exp/mission.py "1014호에 물건을 가져다 두고 와" --obstacles cart@2.03,6.2

# 실제 로봇
python exp/mission.py "1014호에 갔다와" --robot real

# 웹 콘솔에서 명령하고 지켜보기
bash web/mission.sh
```

## 결과

| | 기본 설정 | 최적화 설정 |
|---|---|---|
| 주행 중 경로 수정의 LLM 응답 시간 (중앙값) | 2.33초 | 0.39초 |
| LLM 정답 수 (268문제) | 268 | 268 |
| 시뮬레이션 주행 성공 (16문제) | 11 | 16 |

최적화 설정은 suffix decoding, 8비트 활성값 커널, 응답 길이 단축, 입력 축소를 함께 쓴 것입니다.
기본 설정에서는 응답을 기다리는 동안 1.0 m/s 이상으로 다가오는 장애물과 충돌했습니다.

실제 주행은 일반, 정적 장애물, 동적 장애물 세 가지 상황에서 한 번씩 했고 모두 완료했습니다.

영상 (2배속)

- 시뮬레이션: [정적 장애물](docs/video/sim_static_obstacle.mp4), [동적 장애물](docs/video/sim_dynamic_obstacle.mp4)
- 실제 주행: [정적 장애물](docs/video/real_static_obstacle.mp4), [동적 장애물](docs/video/real_dynamic_obstacle.mp4)
