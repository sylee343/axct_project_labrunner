#!/usr/bin/env python3
"""사용자의 말을 3D scene graph 위의 실행 계획으로 바꾸는 부분: 언어 모델에 넣는 글, 답의 모양, 답의 검사.

    from planner import plan
    result = plan("1014호에 물건을 가져다 두고 와", site="corridor_1")
    result["plan"]       모델이 낸 계획 (아래 SCHEMA 모양)
    result["problems"]   계획을 scene graph 위에서 한 걸음씩 따라가 보며 찾은 잘못 (없으면 빈 목록)

직접 실행:  python3 planner.py "1014호에 물건을 가져다 두고 와"

- 모델에는 scene graph 를 줄인 모양(twin/scene_graph.py 의 llm_view)과 규칙을 주고, 답은 정해진 JSON 모양으로만 받게 한다
  (vLLM 의 structured output. 모델이 모양을 어기는 일이 없다).
- 모델의 답을 그대로 믿지 않는다: 없는 지점, 이어지지 않은 길, 닫힌 문, 물건을 싣지 않고 내리는 순서를 check_plan 이 걸러 낸다.
- 표준 라이브러리만 쓴다. 서버 주소와 열쇠는 llm/out/server.json, ~/.config/labrunner/llm_api_key 에서 읽는다.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twin"))
import scene_graph  # noqa: E402

SKILLS = ("goto", "wait_load", "wait_unload", "say", "wait")
INTENTS = ("deliver", "goto", "return", "patrol", "other", "unclear")
SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "feasible": {"type": "boolean"},
        "reason": {"type": "string"},
        "ask_user": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": list(SKILLS)},
                    "target": {"type": "string"},
                    "route": {"type": "array", "items": {"type": "string"}},
                    "item": {"type": "string"},
                    "text": {"type": "string"},
                    "seconds": {"type": "number"},
                },
                "required": ["skill"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["intent", "feasible", "reason", "ask_user", "steps"],
    "additionalProperties": False,
}

SYSTEM = """너는 실내 심부름 로봇 LabRunner 의 계획 담당이다. 사용자의 말을 읽고, 주어진 3D scene graph(JSON)에 있는 것만 써서 실행 계획을 JSON 으로 낸다.

규칙
1. 방, 문, 지점은 scene graph 에 있는 id 만 쓴다. scene graph 에 없는 곳을 말하면 feasible 을 false 로 하고 steps 를 비운다.
2. 로봇은 robot.skills 에 있는 동작만 한다. robot.cannot 에 있는 일을 시키면 feasible 을 false 로 하고 steps 를 비운다.
3. 이동(goto)은 지점(places)으로만 한다. 목적 지점 하나에 goto 하나를 쓰고, route 에는 로봇이 그때 있는 지점부터 목적 지점까지
   paths 로 바로 이어진 지점을 차례로 모두 적는다. route 의 처음은 로봇이 있는 지점, 끝은 target 이다.
   예: 로봇이 A 에 있고 paths 가 A-B, B-C 일 때 C 로 가려면 {"skill": "goto", "target": "C", "route": ["A", "B", "C"]}
   open 이 false 인 길은 지날 수 없다. 갈 길이 없으면 feasible 을 false 로 하고 steps 를 비운다.
4. 물건을 나르는 일: 로봇이 물건을 싣고 있지 않으면(robot.carrying 이 null) 먼저 그 자리에서 wait_load 로 사람이 싣기를 기다린다.
   전할 곳에 도착하면 wait_unload 로 사람이 내리기를 기다린다. 싣고 내리는 것은 handoff 가 true 인 지점에서만 한다.
   방에 물건을 전할 때는 그 방 안의 handoff 지점으로 간다.
   물건이 무엇인지는 몰라도 된다. 사람이 실어 주는 것을 나르면 되므로 "이거", "물건" 이라고만 해도 되묻지 않는다. 이름을 모르면 item 은 "물건" 으로 적는다.
5. "~하고 와", "~두고 와", "~전해 주고 와", "돌아와" 는 일을 마친 뒤 로봇이 처음 있던 지점으로 돌아오라는 뜻이다: 마지막에 그 지점으로 가는 goto 를 넣는다.
   돌아오라는 말이 없으면 돌아오지 않는다.
6. 어느 곳을 말하는지, 무엇을 하라는 것인지 정할 수 없으면 feasible 을 false 로 하고 ask_user 에 되물을 말을 한국어로 적는다. 물을 것이 없으면 ask_user 는 빈 문자열이다.
   로봇에게 시키는 일이 아닌 말(잡담, 질문)이면 intent 를 other 로, feasible 을 false 로 하고 steps 를 비운다.
7. reason 에는 말을 어떻게 해석했고 왜 그렇게 계획했는지(또는 왜 못 하는지) 한국어 한두 문장으로 적는다.

동작
- {"skill": "goto", "target": 지점 id, "route": [지점 id, ...]}
- {"skill": "wait_load", "item": 물건 이름}      사람이 물건을 싣기를 기다린다
- {"skill": "wait_unload", "item": 물건 이름}    사람이 물건을 내리기를 기다린다
- {"skill": "say", "text": 말할 내용}
- {"skill": "wait", "seconds": 초}

intent 는 deliver(물건 나르기), goto(가기), return(돌아오기), patrol(둘러보기), other, unclear(알 수 없음) 가운데 하나다."""


# 다시 계획하기의 지시문과 답의 모양은 두 판이 있다. 기본은 2. 환경 변수 LABRUNNER_REPLAN=1 이면 1차 실험(2026-12-02)에 쓴 1 을 쓴다.
#   1: 답의 차례가 situation, feasible, steps, reason. steps 를 reason 앞에 둔 것은 steps 가 나오자마자 움직이게 하려던 것인데,
#      모델이 첫 goto 만 쓰고 서둘러 reason 으로 넘어가 남은 동작(wait_unload, 돌아오는 goto)을 빠뜨렸다 (Gemma 4 31B 는 편도에서 3/3, 26B 는 왕복에서도).
#      또 situation 이 맨 앞이라 Gemma 4 26B 는 자리를 보지 않고 늘 moving_obstacle 이라고 답했다.
#   2: moved_m(물체가 움직인 거리)을 먼저 적게 하고, reason 을 steps 앞에 두고, 하던 계획에서 남은 동작의 목록을 준다.
REPLAN_VERSION = int(__import__("os").environ.get("LABRUNNER_REPLAN", "2"))
REPLAN_SCHEMA_V1 = {
    "type": "object",
    "properties": {
        "situation": {"type": "string", "enum": ["static_obstacle", "moving_obstacle"]},
        "feasible": {"type": "boolean"},
        "steps": SCHEMA["properties"]["steps"],
        "reason": {"type": "string"},
    },
    "required": ["situation", "feasible", "steps", "reason"],
    "additionalProperties": False,
}
REPLAN_SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "moved_m": {"type": "number"},
        "situation": {"type": "string", "enum": ["static_obstacle", "moving_obstacle"]},
        "feasible": {"type": "boolean"},
        "reason": {"type": "string"},
        "steps": SCHEMA["properties"]["steps"],
    },
    "required": ["moved_m", "situation", "feasible", "reason", "steps"],
    "additionalProperties": False,
}
REPLAN_SCHEMA = REPLAN_SCHEMA_V2 if REPLAN_VERSION == 2 else REPLAN_SCHEMA_V1

REPLAN_RULES_V2 = """

주행 중에 다시 계획하기 ([방금 일어난 일] 이 있을 때)
8. 로봇은 일을 하던 중이다. scene graph 는 지금 상태로 고쳐져 있다. [하던 계획에서 아직 하지 않은 동작] 을 로봇이 지금 있는 지점(robot.at)에서부터
   다시 계획한다: 그 동작들을 차례대로 빠짐없이 다시 넣고, goto 의 route 만 지금 scene graph 에 맞게 새로 정한다.
   wait_unload 같은 동작을 빼거나 새 동작을 더하지 않는다. 이미 끝난 일은 다시 넣지 않는다.
9. objects 에서 observed 가 있는 것이 방금 라이다로 본 물체다. observed.track 은 그 물체가 최근에 있던 자리(길 위의 거리)다.
   moved_m 에 track 의 처음 자리와 마지막 자리의 차이(m)를 적는다. 그 값이 0.1 보다 작으면 서 있는 물체(situation 은 static_obstacle),
   크면 움직이는 물체(moving_obstacle)다.
10. paths 에서 blocked_by 가 있는 길은 그 물체가 막고 있어 지날 수 없다. 계획 전체에서 쓰지 않는다 (돌아올 때도 쓰지 않는다).
11. paths 에서 width_m 이 있는 길은 방금 라이다로 잰 임시 우회로이고, width_m 은 그 길의 가장 좁은 폭이다.
    width_m 이 robot.needs_width_m 보다 좁은 길은 지날 수 없다. 지날 수 있는 우회로가 여럿이면 width_m 이 가장 큰 쪽으로 간다.
12. 지날 수 있는 길이 하나도 없으면 feasible 을 false 로 하고 steps 를 비운다 (로봇은 그 자리에 서서 사람에게 알린다).
13. reason 은 한국어 한 문장으로 짧게 적는다."""

REPLAN_RULES = """

주행 중에 다시 계획하기 ([방금 일어난 일] 이 있을 때)
8. 로봇은 일을 하던 중이다. scene graph 는 지금 상태로 고쳐져 있다. [처음 받은 말] 의 일 가운데 아직 남은 것을, 로봇이 지금 있는 지점(robot.at)에서부터 다시 계획한다.
   이미 끝난 일은 다시 넣지 않는다. 물건을 싣고 있으면(robot.carrying) 다시 싣지 않는다.
9. objects 에서 observed 가 있는 것이 방금 라이다로 본 물체다. observed.track 은 그 물체가 최근에 있던 자리(길 위의 거리)다.
   자리가 그대로면 서 있는 물체, 변하면 움직이는 물체다. situation 에 static_obstacle(서 있음) 또는 moving_obstacle(움직임)을 적는다.
10. paths 에서 blocked_by 가 있는 길은 그 물체가 막고 있어 지날 수 없다. 계획 전체에서 쓰지 않는다 (돌아올 때도 쓰지 않는다).
11. paths 에서 width_m 이 있는 길은 방금 라이다로 잰 임시 우회로이고, width_m 은 그 길의 가장 좁은 폭이다.
    width_m 이 robot.needs_width_m 보다 좁은 길은 지날 수 없다. 지날 수 있는 우회로가 여럿이면 width_m 이 가장 큰 쪽으로 간다.
12. 지날 수 있는 길이 하나도 없으면 feasible 을 false 로 하고 steps 를 비운다 (로봇은 그 자리에 서서 사람에게 알린다).
13. reason 은 한국어 한 문장으로 짧게 적는다."""


# ── 2차 실험(2026-12-03)부터 쓰는 세 가지 ──
# 주행하며 scene graph 를 고쳐 가는 흐름(exp/twin_live.py, exp/executor.py)에서 언어 모델에 묻는 때가 셋이다.
#   plan      말을 받았을 때. scene graph 에 전에 본 물체가 남아 있으면 TWIN_RULES 를 붙인다.
#   repair    가던 길이 막혔을 때 (주행 중, 시간이 급하다). 가던 곳까지의 길만 다시 받는다: 넣는 글도 답도 짧아 빨리 온다.
#   cont      동작 하나를 마치고 다음 이동을 시작하기 전, 계획을 세운 뒤에 scene graph 가 바뀌었을 때 (서 있는 동안). 남은 동작을 다시 받는다.
# 2차 실험을 한 뒤 고친 것 (RULES_VERSION 2):
#   - CONTINUE_RULES 의 8번에 두 줄을 더했다. 로봇이 임시 지점에 서서 다시 계획할 때 두 모델 모두 "돌아와"를 '지금 있는 임시 지점으로 돌아와'로 다시 풀었기 때문이다.
#   - 검사에 '쓸데없는 들름'을 더했다 (scene_graph.route_detours). Gemma 4 26B 가 길 고치기에서 떠나온 지점으로 되돌아갔다가 우회로로 가는 길을 자주 냈다.
#   - 남은 일 다시 계획의 답이 남은 동작을 그대로 담았는지 검사한다 (same_actions).
RULES_VERSION = 2
TWIN_RULES = """

전에 본 물체가 scene graph 에 있을 때
8. objects 에서 observed 가 있는 것은 로봇이 전에 라이다로 본, 지도에 없던 물체다. 아직 그 자리에 있다고 보고 계획한다.
9. paths 에서 blocked_by 가 있는 길은 그 물체가 막고 있어 지날 수 없다.
10. paths 에서 width_m 이 있는 길은 그 물체 옆으로 라이다로 잰 우회로이고, width_m 은 그 길의 가장 좁은 폭이다.
    width_m 이 robot.needs_width_m 보다 좁은 길은 지날 수 없다. 지날 수 있는 우회로가 여럿이면 width_m 이 가장 큰 쪽으로 간다.
11. 막힌 길을 지나지 않고는 갈 수 없으면 feasible 을 false 로 하고 steps 를 비운다. reason 에 무엇이 막고 있는지 적는다."""

REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "moved_m": {"type": "number"},
        "situation": {"type": "string", "enum": ["static_obstacle", "moving_obstacle"]},
        "passable": {"type": "array", "items": {"type": "string"}},
        "feasible": {"type": "boolean"},
        "route": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["moved_m", "situation", "passable", "feasible", "route"],
    "additionalProperties": False,
}

# 길 고치기는 주행 중에 묻는다: 빨리 와야 한다. 그래서 지시문을 따로 짧게 두고, scene graph 도 지점·길·방금 본 물체·로봇만 추려 준다
# (route_view. 방과 문, 가구를 빼면 넣는 글이 3분의 1로 줄어 첫 글자가 나오기까지의 시간이 준다. 문을 지날 수 있는지는 길의 open 에 이미 들어 있다).
REPAIR_SYSTEM = """너는 실내 심부름 로봇 LabRunner 의 길 담당이다. 로봇이 가던 길이 지도에 없는 물체로 막혔다. 주어진 scene graph(JSON. 지점 places, 길 paths, 방금 본 물체 objects, 로봇 robot)를 읽고, 로봇이 지금 있는 지점에서 가던 곳까지 가는 새 길을 JSON 으로 낸다.

답의 모양: {"moved_m": 수, "situation": "static_obstacle" 또는 "moving_obstacle", "passable": [우회 지점 id, ...], "feasible": true 또는 false, "route": [지점 id, ...]}

규칙
1. route 는 robot.at 에서 시작해 [가던 곳] 에서 끝나고, paths 로 바로 이어진 지점을 차례로 모두 적는다. 지점은 places 에 있는 id 만 쓴다. paths 는 양쪽으로 갈 수 있다.
2. open 이 false 인 길과 blocked_by 가 있는 길(그 물체가 막고 있다)은 지날 수 없다.
3. width_m 이 있는 길은 방금 라이다로 잰 임시 우회로이고, width_m 은 그 길의 가장 좁은 폭이다. width_m 이 robot.needs_width_m 보다 좁은 길은 지날 수 없다.
   passable 에는 지날 수 있는 우회 지점의 id 를 모두 적는다 (없으면 빈 목록). 지날 수 있는 우회로가 여럿이면 width_m 이 가장 큰 쪽으로 간다.
4. objects 의 observed.track 은 그 물체가 최근에 있던 자리(길 위의 거리)다. moved_m 에 track 의 처음 자리와 마지막 자리의 차이(m)를 적는다.
   그 값이 0.1 보다 작으면 서 있는 물체(static_obstacle), 크면 움직이는 물체(moving_obstacle)다.
5. 되돌아가지 않는다. 가던 방향으로 이어지는 가장 짧은 길을 고른다.
6. 지날 수 있는 길이 하나도 없으면 feasible 을 false 로 하고 route 를 비운다 (로봇은 그 자리에 서서 사람에게 알린다)."""

# 3차 실험(2026-12-07): 길 고치기의 답을 짧게 한 모양. 응답 시간의 대부분이 답의 토큰 수에 비례하기 때문이다.
#   full  위의 모양 (기본)
#   lean  passable 을 뺀다
#   mini  {"moving": 참/거짓, "route": [...]} 만 낸다. 못 가면 route 를 비운다
#   slim  {"moved_m", "feasible", "route"}. situation 은 moved_m 에서 계산한다
# 어느 모양으로 받든 repair() 가 돌려주는 plan 은 full 의 항목 이름으로 맞춘다 (없는 항목은 None).
REPAIR_SCHEMA_LEAN = {
    "type": "object",
    "properties": {k: v for k, v in REPAIR_SCHEMA["properties"].items() if k != "passable"},
    "required": ["moved_m", "situation", "feasible", "route"],
    "additionalProperties": False,
}
REPAIR_SCHEMA_MINI = {
    "type": "object",
    "properties": {"moving": {"type": "boolean"}, "route": {"type": "array", "items": {"type": "string"}}},
    "required": ["moving", "route"],
    "additionalProperties": False,
}
REPAIR_SYSTEM_LEAN = REPAIR_SYSTEM.replace(' "passable": [우회 지점 id, ...],', "").replace(
    "\n   passable 에는 지날 수 있는 우회 지점의 id 를 모두 적는다 (없으면 빈 목록). 지날 수 있는 우회로가 여럿이면", "\n   지날 수 있는 우회로가 여럿이면")
REPAIR_SYSTEM_MINI = REPAIR_SYSTEM_LEAN.replace(
    '{"moved_m": 수, "situation": "static_obstacle" 또는 "moving_obstacle", "feasible": true 또는 false, "route": [지점 id, ...]}',
    '{"moving": true 또는 false, "route": [지점 id, ...]}').replace(
    "moved_m 에 track 의 처음 자리와 마지막 자리의 차이(m)를 적는다.\n   그 값이 0.1 보다 작으면 서 있는 물체(static_obstacle), 크면 움직이는 물체(moving_obstacle)다.",
    "track 의 처음 자리와 마지막 자리의 차이가 0.1 m 보다 작으면 서 있는 물체(moving 은 false), 크면 움직이는 물체(moving 은 true)다.").replace(
    "feasible 을 false 로 하고 route 를 비운다", "route 를 빈 목록으로 낸다")
# slim: mini 에서 드러난 것 때문에 만든 모양이다. 답에서 feasible 과 moved_m 을 빼자 31B 가 '지날 곳이 없는' 문제 15개 가운데 4개에서 못 간다고 하지 않고
# 엉뚱한 길을 냈고, 서 있는 물체 2개를 움직인다고 했다: 그 항목들은 모델이 판단을 적어 두는 자리였다. 그래서 둘은 남기고, 거기서 계산으로 나오는 situation 만 뺀다.
REPAIR_SCHEMA_SLIM = {
    "type": "object",
    "properties": {k: v for k, v in REPAIR_SCHEMA["properties"].items() if k in ("moved_m", "feasible", "route")},
    "required": ["moved_m", "feasible", "route"],
    "additionalProperties": False,
}
REPAIR_SYSTEM_SLIM = REPAIR_SYSTEM_LEAN.replace(' "situation": "static_obstacle" 또는 "moving_obstacle",', "").replace(
    "\n   그 값이 0.1 보다 작으면 서 있는 물체(static_obstacle), 크면 움직이는 물체(moving_obstacle)다.", " (서 있는 물체면 0 에 가깝다.)")
assert "situation" not in REPAIR_SYSTEM_SLIM and "static_obstacle" not in REPAIR_SYSTEM_SLIM and "moved_m" in REPAIR_SYSTEM_SLIM
REPAIR_FORMATS = {"full": (REPAIR_SCHEMA, REPAIR_SYSTEM), "lean": (REPAIR_SCHEMA_LEAN, REPAIR_SYSTEM_LEAN), "mini": (REPAIR_SCHEMA_MINI, REPAIR_SYSTEM_MINI),
                  "slim": (REPAIR_SCHEMA_SLIM, REPAIR_SYSTEM_SLIM)}
REPAIR_FORMAT = __import__("os").environ.get("LABRUNNER_REPAIR_FORMAT", "full")
assert REPAIR_SYSTEM_LEAN != REPAIR_SYSTEM and "passable" not in REPAIR_SYSTEM_LEAN and "moved_m" not in REPAIR_SYSTEM_MINI and "feasible" not in REPAIR_SYSTEM_MINI


def repair_full(p, fmt):
    """짧은 모양으로 받은 답을 full 의 항목 이름으로 맞춘다."""
    if fmt == "mini":
        return {"moved_m": None, "situation": "moving_obstacle" if p["moving"] else "static_obstacle", "passable": None, "feasible": bool(p["route"]), "route": p["route"]}
    if fmt == "lean":
        return dict(p, passable=None)
    if fmt == "slim":                                      # 서 있음/움직임은 모델이 적은 moved_m 에서 계산한다 (규칙 4 의 기준 0.1 m)
        return {"moved_m": p["moved_m"], "situation": "moving_obstacle" if abs(p["moved_m"]) >= 0.1 else "static_obstacle", "passable": None,
                "feasible": p["feasible"], "route": p["route"]}
    return p


CONTINUE_SCHEMA = {
    "type": "object",
    "properties": {
        "feasible": {"type": "boolean"},
        "reason": {"type": "string"},
        "steps": SCHEMA["properties"]["steps"],
    },
    "required": ["feasible", "reason", "steps"],
    "additionalProperties": False,
}

CONTINUE_RULES = """

일을 하다가 남은 일을 다시 계획하기 ([scene graph 가 바뀐 점] 이 있을 때)
이때 답의 모양: {"feasible": true 또는 false, "reason": 글, "steps": [동작, ...]}
8. 로봇은 일을 하던 중이고, 처음 계획을 세운 뒤에 scene graph 가 바뀌었다. [하던 계획에서 아직 하지 않은 동작] 을 로봇이 지금 있는 지점(robot.at)에서부터 다시 계획한다:
   그 동작들을 차례대로 빠짐없이 다시 넣고, goto 의 route 만 지금 scene graph 에 맞게 새로 정한다. 동작을 빼거나 새 동작을 더하지 않는다. 이미 끝난 일은 다시 넣지 않는다.
   [처음 받은 말] 은 참고로만 준다. 그 말을 다시 해석하지 않는다: "돌아와"가 가리키는 곳은 이미 남은 동작의 target 에 들어 있다.
   robot.at 이 주행 중에 만든 임시 지점이어도 그 지점은 돌아갈 곳이 아니다. 로봇이 떠나면 없어지므로 그 지점을 지나는 길도 뒤의 동작에 쓰지 않는다.
9. objects 에서 observed 가 있는 것은 로봇이 라이다로 본, 지도에 없던 물체다. 아직 그 자리에 있다고 보고 계획한다.
10. paths 에서 blocked_by 가 있는 길은 그 물체가 막고 있어 지날 수 없다. 계획 전체에서 쓰지 않는다.
11. paths 에서 width_m 이 있는 길은 그 물체 옆으로 라이다로 잰 우회로이고, width_m 은 그 길의 가장 좁은 폭이다.
    width_m 이 robot.needs_width_m 보다 좁은 길은 지날 수 없다. 지날 수 있는 우회로가 여럿이면 width_m 이 가장 큰 쪽으로 간다.
12. 막힌 길을 지나지 않고는 갈 수 없으면 feasible 을 false 로 하고 steps 를 비운다.
13. reason 은 한국어 한 문장으로 짧게 적는다."""


def messages(view, command, rules=""):
    return [{"role": "system", "content": SYSTEM + rules},
            {"role": "user", "content": "[3D scene graph]\n" + json.dumps(view, ensure_ascii=False) + "\n\n[사용자의 말]\n" + command}]


def hide_judgement(view, fresh=True):
    """모델에 줄 때는 우회로의 open 을 뺀다. 지날 수 있는지는 모델이 width_m 과 robot.needs_width_m 을 견주어 정하게 한다
    (검사하는 쪽은 open 을 그대로 쓴다). fresh 는 방금 본 것인가(주행 중) 전에 본 것인가(기억)."""
    v = dict(view, paths=[{k: x for k, x in p.items() if not ("width_m" in p and k == "open")} for p in view["paths"]])
    v["notes"] = view["notes"] + [("width_m 이 있는 길은 방금 라이다로 잰 임시 우회로다" if fresh else "width_m 이 있는 길은 지도에 없던 물체 옆으로 라이다로 잰 우회로다"),
                                  "blocked_by 가 있는 길은 그 물체가 막고 있다"]
    return v


def route_view(view):
    """주행 중 길 고치기에 주는 줄인 scene graph: 지점, 길, 방금 본 물체, 로봇."""
    v = hide_judgement(view)
    return {"places": [{"id": p["id"], "name": p["name"]} for p in v["places"]],
            "paths": [{k: x for k, x in p.items() if k not in ("via_door", "verified")} for p in v["paths"]],
            "objects": [o for o in v["objects"] if o.get("observed")],
            "robot": {"at": v["robot"]["at"], "needs_width_m": v["robot"].get("needs_width_m")}}


def route_view_compact(view):
    """route_view 를 더 줄인 것 (3차 실험): 지점은 id 만, 길은 from·to·m 과 막힘·폭만, 물체는 본 것만.
    suffix decoding 으로 답을 내는 시간이 줄고 나면 넣은 글을 읽는 시간(첫 토큰까지)이 응답 시간의 절반을 넘는다: 넣는 글이 1,300 → 800 토큰쯤으로 준다."""
    v = hide_judgement(view)
    at = v["robot"]["at"]
    near = {q for p in v["paths"] if at in (p["from"], p["to"]) for q in (p["from"], p["to"])} - {at}      # 로봇이 있는 지점과 바로 이어진 지점들
    paths = []
    for p in v["paths"]:
        if "width_m" in p and p["from"] in near and p["to"] in near:
            continue        # 떠나온 지점에서 우회로로 들어가는 길: 로봇은 이미 그 지점을 지났다. 빼면 글이 줄고, 되돌아갔다가 우회하는 답(26B 가 자주 냈다)을 낼 까닭도 없어진다
        q = {"from": p["from"], "to": p["to"], "m": p.get("m")}
        if p.get("open") is False and "blocked_by" not in p:
            q["open"] = False
        q.update({k: p[k] for k in ("width_m", "blocked_by") if k in p})
        paths.append(q)
    objects = [dict({"id": o["id"]}, **{k: x for k, x in o["observed"].items() if k != "by"}) for o in v["objects"] if o.get("observed")]
    return {"places": [p["id"] for p in v["places"]], "paths": paths, "objects": objects,
            "robot": {"at": v["robot"]["at"], "needs_width_m": v["robot"].get("needs_width_m")}}


REPAIR_VIEW = __import__("os").environ.get("LABRUNNER_REPAIR_VIEW", "std")


def rest_lines(steps, first_number, in_progress=True):
    """하던 계획에서 아직 하지 않은 동작을 글로 (in_progress 면 steps 의 첫 동작이 가던 goto 다)."""
    out = []
    for i, s in enumerate(steps):
        k = s.get("skill")
        if k == "goto":
            out.append(f"{first_number + i}. goto {s.get('target')}" + (" (가던 중이었다)" if i == 0 and in_progress else ""))
        elif k in ("wait_load", "wait_unload"):
            out.append(f"{first_number + i}. {k} {s.get('item') or '물건'}")
        else:
            out.append(f"{first_number + i}. {k}")
    return out


def messages_replan(view, command, done, event, rest=None):
    """주행 중에 다시 계획할 때 넣는 글. done 은 끝난 일의 목록(글. 마지막 줄은 가던 goto), event 는 방금 일어난 일(글),
    rest 는 하던 계획에서 아직 하지 않은 동작의 목록(글. rest_lines 가 만든다)."""
    if REPLAN_VERSION == 2 and rest:
        return [{"role": "system", "content": SYSTEM + REPLAN_RULES_V2},
                {"role": "user", "content": "[3D scene graph]\n" + json.dumps(hide_judgement(view), ensure_ascii=False)
                                            + "\n\n[처음 받은 말]\n" + command
                                            + "\n\n[끝난 일]\n" + ("\n".join(done[:-1]) if len(done) > 1 else "없음")
                                            + "\n\n[하던 계획에서 아직 하지 않은 동작]\n" + "\n".join(rest)
                                            + "\n\n[방금 일어난 일]\n" + event}]
    return [{"role": "system", "content": SYSTEM + REPLAN_RULES},
            {"role": "user", "content": "[3D scene graph]\n" + json.dumps(hide_judgement(view), ensure_ascii=False)
                                        + "\n\n[처음 받은 말]\n" + command
                                        + "\n\n[끝난 일]\n" + ("\n".join(done) if done else "없음")
                                        + "\n\n[방금 일어난 일]\n" + event}]


def retry_messages(msgs, answer, problems):
    """검사에서 걸린 답을 고치게 할 때 넣는 글 (앞의 대화 뒤에 붙인다)."""
    return msgs + [{"role": "assistant", "content": answer},
                   {"role": "user", "content": "이 계획을 scene graph 위에서 따라가 보니 문제가 있다:\n- " + "\n- ".join(problems)
                                               + "\n규칙을 다시 읽고 고친 계획을 같은 JSON 모양으로 내라."}]


def server():
    """켜 둔 서버의 (주소, 열쇠, 모델 이름)."""
    slot = __import__("os").environ.get("LABRUNNER_LLM_SLOT", "")
    st = json.loads((HERE / "out" / (f"server_{slot}.json" if slot else "server.json")).read_text())
    if not st.get("port"):
        raise RuntimeError("언어 모델 서버가 꺼져 있습니다. bash llm/serve.sh start")
    key = (Path.home() / ".config" / "labrunner" / "llm_api_key").read_text().strip()
    return f"http://127.0.0.1:{st['port']}/v1", key, st["model"]


def ask(base, key, model, msgs, extra=None, max_tokens=1500, temperature=0.0, timeout=300.0, schema=SCHEMA, stream=False):
    """모델에 묻는다 (_ask 참고). 환경 변수 LABRUNNER_LLM_LOCK 에 파일 이름을 주면, 같은 파일을 쓰는 프로그램끼리 한 번에 하나씩만 묻는다:
    실험 여러 줄기가 한 모델을 함께 쓸 때 호출이 겹쳐 응답 시간이 늘어나는 것을 막는다. 차례를 기다린 시간은 seconds 에 넣지 않고 lock_wait 에 적는다."""
    path = __import__("os").environ.get("LABRUNNER_LLM_LOCK")
    if not path:
        return _ask(base, key, model, msgs, extra, max_tokens, temperature, timeout, schema, stream)
    import fcntl
    t0 = time.time()
    with open(path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            waited = time.time() - t0
            return dict(_ask(base, key, model, msgs, extra, max_tokens, temperature, timeout, schema, stream), lock_wait=round(waited, 2))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _ask(base, key, model, msgs, extra=None, max_tokens=1500, temperature=0.0, timeout=300.0, schema=SCHEMA, stream=False):
    """모델에 묻는다. {"content", "reasoning", "seconds", "usage"}
    stream 이 참이면 답을 나오는 대로 받아 시간을 나눠 잰다: first(첫 토큰까지), first_content(생각 과정이 끝나고 답의 첫 글자까지),
    steps_at(답에서 steps 가 다 나온 때. 그 뒤에 reason 이 오는 모양일 때만), seconds(답 전체)."""
    body = {"model": model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens, "seed": 0}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema, "strict": True}}
    body.update(extra or {})
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    if stream:
        content, reasoning, usage, finish = [], [], {}, None
        first = first_content = steps_at = None
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    d = json.loads(line[5:])
                except ValueError:
                    continue
                usage = d.get("usage") or usage
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece, think = delta.get("content") or "", delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (piece or think) and first is None:
                        first = time.time() - t0
                    if think:
                        reasoning.append(think)
                    if piece:
                        if first_content is None:
                            first_content = time.time() - t0
                        content.append(piece)
                        if steps_at is None and '"reason"' in piece + "".join(content[-4:]):
                            text = "".join(content)
                            if '"steps"' in text and text.rfind('"reason"') > text.find('"steps"'):
                                steps_at = time.time() - t0
                    finish = ch.get("finish_reason") or finish
        rnd = lambda v: None if v is None else round(v, 2)      # noqa: E731
        return {"content": "".join(content), "reasoning": "".join(reasoning), "seconds": round(time.time() - t0, 2), "usage": usage, "finish": finish,
                "first": rnd(first), "first_content": rnd(first_content), "steps_at": rnd(steps_at)}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    msg = out["choices"][0]["message"]
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "seconds": round(time.time() - t0, 2), "usage": out.get("usage", {}), "finish": out["choices"][0].get("finish_reason")}


def parse(content):
    """모델의 답에서 JSON 을 꺼낸다. 답을 ```json 으로 감싸거나 앞뒤에 말을 붙인 경우도 받아 준다. 못 꺼내면 ValueError."""
    t = content.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("JSON 이 없다")
    return json.loads(t[a:b + 1])


def tidy_routes(p):
    """답의 길에서 같은 지점이 이어 나오면 하나로 줄인다 (그 자리에서 고친다). 줄인 곳이 있으면 참.
    모델이 길의 이음매 지점을 두 번 적을 때가 있다 (["B1_east", "C_1014", "C_1014", "P2"]. 3차 실험에서 넣는 글을 줄였을 때 128문제 중 3 ~ 12개).
    검사(scene_graph.check_route)는 원래 이것을 틀렸다고 보지 않는데 실행기는 그 길을 그리지 못해 주행이 멈췄다: 뜻이 분명하므로 여기서 고쳐 넘긴다."""
    def tidy(route):
        return [x for i, x in enumerate(route) if i == 0 or x != route[i - 1]]
    changed = False
    if isinstance(p, dict):
        holders = [p] + [s for s in p.get("steps") or [] if isinstance(s, dict)] if isinstance(p.get("steps"), list) else [p]
        for h in holders:
            r = h.get("route")
            if isinstance(r, list) and all(isinstance(x, str) for x in r):
                t = tidy(r)
                if len(t) != len(r):
                    h["route"], changed = t, True
    return changed


def schema_problems(p, schema=SCHEMA):
    """답이 정한 모양인지 본다 (서버가 모양을 강제하지 못한 경우를 위한 검사). 어긴 점의 목록."""
    bad = []
    if not isinstance(p, dict):
        return ["답이 사전(object)이 아니다"]
    types = {"string": str, "boolean": bool, "array": list, "number": (int, float)}
    for k in schema["required"]:
        spec = schema["properties"][k]
        if k not in p:
            bad.append(f"{k} 가 없다")
        elif not isinstance(p[k], types[spec["type"]]):
            bad.append(f"{k} 의 형이 다르다")
        elif "enum" in spec and p[k] not in spec["enum"]:
            bad.append(f"모르는 {k} {p[k]}")
    for extra in set(p) - set(schema["properties"]):
        bad.append(f"정해지지 않은 항목 {extra}")
    for i, s_ in enumerate(p.get("steps") if isinstance(p.get("steps"), list) else [], 1):
        if not isinstance(s_, dict) or s_.get("skill") not in SKILLS:
            bad.append(f"{i}번 동작의 모양이 다르다")
        else:
            for extra in set(s_) - set(SCHEMA["properties"]["steps"]["items"]["properties"]):
                bad.append(f"{i}번 동작에 정해지지 않은 항목 {extra}")
    return bad


def check_plan(graph, plan_, state=None):
    """계획을 scene graph 위에서 한 걸음씩 따라가 본다. 잘못을 글로 적은 목록을 준다 (없으면 빈 목록)."""
    view = scene_graph.llm_view(graph, state)
    places = {p["id"]: p for p in view["places"]}
    pos, carrying = view["robot"]["at"], view["robot"]["carrying"]
    problems = []
    steps = plan_.get("steps", [])
    if not plan_.get("feasible") and any(s.get("skill") == "goto" for s in steps):
        problems.append("못 한다고 하면서 이동 계획을 냈다")
    for i, s in enumerate(steps, 1):
        k = s.get("skill")
        if k not in view["robot"]["skills"]:
            problems.append(f"{i}번: 로봇에 없는 동작 {k}")
        elif k == "goto":
            tgt, route = s.get("target"), s.get("route") or []
            if tgt not in places:
                problems.append(f"{i}번: 그래프에 없는 지점 {tgt}")
                continue
            if not route:
                problems.append(f"{i}번: route 가 없다")
            else:
                if route[0] != pos:
                    problems.append(f"{i}번: route 가 로봇이 있는 {pos} 에서 시작하지 않는다 ({route[0]})")
                if route[-1] != tgt:
                    problems.append(f"{i}번: route 가 목적 지점 {tgt} 에서 끝나지 않는다 ({route[-1]})")
                ok, why = scene_graph.check_route(graph, route, state)
                if not ok:
                    problems.append(f"{i}번: {why}")
                else:
                    problems += [f"{i}번: {a} 에서 {c} 로 바로 가는 길이 있는데 {b} 를 거쳐 돌아간다" for a, b, c in scene_graph.route_detours(graph, route, state)]
            pos = tgt
        elif k in ("wait_load", "wait_unload"):
            if not places.get(pos, {}).get("handoff"):
                problems.append(f"{i}번: {pos} 는 물건을 싣고 내리는 지점이 아니다")
            if k == "wait_load":
                if carrying:
                    problems.append(f"{i}번: 이미 싣고 있는데({carrying}) 또 싣는다")
                carrying = s.get("item") or "물건"
            else:
                if not carrying:
                    problems.append(f"{i}번: 싣지 않은 물건을 내린다")
                carrying = None
    return problems


def model_entry(model):
    """모델 목록(models.json 과 실험용 models_*.json)에서 그 모델의 항목."""
    for f in sorted(HERE.glob("models*.json")):
        m = json.loads(f.read_text(encoding="utf-8")).get("models", {}).get(model)
        if m:
            return m
    return {}


def think_extra(model, think):
    return model_entry(model).get("think_on" if think else "think_off", {})


def judge(r, graph, state, schema, msgs, model):
    """모델의 답(ask 의 결과)을 풀어 검사한 것을 붙인다: plan, problems, messages(고쳐 묻기에 쓴다)."""
    try:
        p = parse(r["content"])
    except ValueError:
        return dict(r, model=model, plan=None, problems=["답이 JSON 이 아니다"], messages=msgs)
    tidied = tidy_routes(p)
    bad = schema_problems(p, schema)
    return dict(r, model=model, plan=p, problems=bad or check_plan(graph, p, state), messages=msgs, tidied=tidied)


def plan(command, site="corridor_1", state=None, think=False, graph=None, stream=False, msgs=None, remembered=False):
    """말 한마디를 계획으로. 서버가 켜져 있어야 한다. msgs 를 주면 그 대화로 묻는다 (고쳐 묻기).
    remembered 가 참이면 scene graph 에 전에 본 물체(막힌 길, 우회로)가 남아 있다는 뜻이다: 그 규칙을 붙인다."""
    base, key, model = server()
    graph = graph or scene_graph.load(site)
    if msgs is None and remembered:
        msgs = messages(hide_judgement(scene_graph.llm_view(graph, state), fresh=False), command, TWIN_RULES)
    msgs = msgs or messages(scene_graph.llm_view(graph, state), command)
    r = ask(base, key, model, msgs, think_extra(model, think), max_tokens=4000 if think else 1500, stream=stream)
    return judge(r, graph, state, SCHEMA, msgs, model)


def replan(command, graph, state, done, event, think=False, stream=True, msgs=None, rest=None):
    """주행 중에 다시 계획한다. graph 는 지금 상태로 고친 scene graph (본 물체, 막힌 길, 임시 우회로가 들어 있다)."""
    base, key, model = server()
    msgs = msgs or messages_replan(scene_graph.llm_view(graph, state), command, done, event, rest)
    r = ask(base, key, model, msgs, think_extra(model, think), max_tokens=4000 if think else 1200, schema=REPLAN_SCHEMA, stream=stream)
    return judge(r, graph, state, REPLAN_SCHEMA, msgs, model)


def repair_problems(graph, p, state, target, fmt="full"):
    """길 고치기의 답(받은 모양 그대로)을 scene graph 위에서 따라가 본다."""
    bad = schema_problems(p, REPAIR_FORMATS[fmt][0])
    if bad:
        return bad
    p = repair_full(p, fmt)
    route, at = p["route"], scene_graph.llm_view(graph, state)["robot"]["at"]
    if not p["feasible"]:
        return ["못 간다고 하면서 route 를 냈다"] if route else []
    if not route:
        return ["route 가 없다"]
    if route[0] != at:
        bad.append(f"route 가 로봇이 있는 {at} 에서 시작하지 않는다 ({route[0]})")
    if route[-1] != target:
        bad.append(f"route 가 가던 곳 {target} 에서 끝나지 않는다 ({route[-1]})")
    ok, why = scene_graph.check_route(graph, route, state)
    if not ok:
        bad.append(why)
    else:
        bad += [f"{a} 에서 {c} 로 바로 가는 길이 있는데 {b} 를 거쳐 되돌아간다" for a, b, c in scene_graph.route_detours(graph, route, state)]
    return bad


def repair(graph, state, target, event, going="", think=False, stream=True, msgs=None, fmt=None, view=None):
    """주행 중에 가던 길이 막혔을 때: 가던 곳(target)까지의 길만 다시 받는다. graph 는 본 물체, 막힌 길, 임시 우회로를 넣은 scene graph.
    결과의 plan 은 {"moved_m", "situation", "passable", "feasible", "route"}. fmt 는 답의 모양(full, lean, slim, mini. 기본은 환경 변수 LABRUNNER_REPAIR_FORMAT, 없으면 full),
    view 는 넣는 scene graph 의 모양(std, compact. 기본은 환경 변수 LABRUNNER_REPAIR_VIEW, 없으면 std)."""
    base, key, model = server()
    fmt, view = fmt or REPAIR_FORMAT, view or REPAIR_VIEW
    schema, system = REPAIR_FORMATS[fmt]
    if view == "compact":
        system = system.replace("objects 의 observed.track 은", "objects 의 track 은")
    shown = (route_view_compact if view == "compact" else route_view)(scene_graph.llm_view(graph, state))
    msgs = msgs or [{"role": "system", "content": system},
                    {"role": "user", "content": "[scene graph]\n" + json.dumps(shown, ensure_ascii=False)
                                                + "\n\n[가던 곳]\n" + target + (f" ({going})" if going else "")
                                                + "\n\n[방금 일어난 일]\n" + event}]
    r = ask(base, key, model, msgs, think_extra(model, think), max_tokens=4000 if think else 400, schema=schema, stream=stream)
    try:
        p = parse(r["content"])
    except ValueError:
        return dict(r, model=model, plan=None, problems=["답이 JSON 이 아니다"], messages=msgs, format=fmt, view=view)
    tidied = tidy_routes(p)
    bad = repair_problems(graph, p, state, target, fmt)
    shaped = not schema_problems(p, schema)
    return dict(r, model=model, plan=repair_full(p, fmt) if shaped else p, problems=bad, messages=msgs, format=fmt, view=view, tidied=tidied)


def same_actions(p, steps):
    """남은 일 다시 계획의 답이 남은 동작을 그대로 담았는가: 동작의 종류와 차례, goto 의 목적 지점이 같아야 한다 (길만 바뀔 수 있다). 어긴 점의 목록."""
    if not p.get("feasible"):
        return []
    want = [(s.get("skill"), s.get("target")) for s in steps]
    got = [(s.get("skill"), s.get("target")) for s in p.get("steps", [])]
    if got == want:
        return []
    show = lambda v: ", ".join(k + (f" {t}" if t else "") for k, t in v) or "없음"      # noqa: E731
    return [f"남은 동작이 달라졌다. [하던 계획에서 아직 하지 않은 동작] 과 같은 동작을 같은 차례로 넣어야 한다 (goto 의 target 도 그대로, route 만 새로). "
            f"넣어야 하는 것: {show(want)}. 받은 것: {show(got)}"]


def cont(command, graph, state, done, rest, changes, think=False, stream=True, msgs=None, steps=None):
    """일을 하다가 scene graph 가 바뀌었을 때 남은 동작을 다시 받는다 (로봇이 서 있는 동안 묻는다).
    done 은 끝난 일(글), rest 는 아직 하지 않은 동작(글. rest_lines), changes 는 scene graph 가 바뀐 점(글의 목록).
    steps(남은 동작)를 주면 답이 그 동작들을 그대로 담았는지도 검사한다."""
    base, key, model = server()
    msgs = msgs or [{"role": "system", "content": SYSTEM + CONTINUE_RULES},
                    {"role": "user", "content": "[3D scene graph]\n" + json.dumps(hide_judgement(scene_graph.llm_view(graph, state), fresh=False), ensure_ascii=False)
                                                + "\n\n[처음 받은 말]\n" + command
                                                + "\n\n[끝난 일]\n" + ("\n".join(done) if done else "없음")
                                                + "\n\n[하던 계획에서 아직 하지 않은 동작]\n" + "\n".join(rest)
                                                + "\n\n[scene graph 가 바뀐 점]\n" + "\n".join("- " + c for c in changes)}]
    r = ask(base, key, model, msgs, think_extra(model, think), max_tokens=4000 if think else 1200, schema=CONTINUE_SCHEMA, stream=stream)
    r = judge(r, graph, state, CONTINUE_SCHEMA, msgs, model)
    if steps is not None and r["plan"] is not None and not r["problems"]:
        r["problems"] = same_actions(r["plan"], steps)
    return r


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    r = plan(" ".join(a for a in sys.argv[1:] if a != "--think"), think="--think" in sys.argv)
    print(f"모델 {r['model']}, {r['seconds']}초, 낸 토큰 {r['usage'].get('completion_tokens')}")
    print(json.dumps(r["plan"], ensure_ascii=False, indent=1))
    print("검사: " + ("문제 없음" if not r["problems"] else "; ".join(r["problems"])))


if __name__ == "__main__":
    main()
