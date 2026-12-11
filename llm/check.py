#!/usr/bin/env python3
"""켜 둔 언어 모델 서버가 쓸 수 있는 상태인지 본다 (1분 안쪽).

    bash llm/serve.sh start
    python3 llm/check.py

확인하는 것
  - 서버가 응답하고, 열쇠 없이는 쓸 수 없다
  - 한국어로 묻고 한국어로 답한다
  - 답의 모양을 서버가 강제한다 (모델이 스스로는 고르지 않을 모양을 시켜 본다. 생각 과정을 껐을 때와 켰을 때)
  - "1014호에 물건을 가져다 두고 와" 를 계획으로 바꾸고, 그 계획이 3D scene graph 위에서 말이 된다
끝날 때 모두 통과하면 0, 아니면 1.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planner  # noqa: E402
from planner import scene_graph  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""), flush=True)


def main():
    try:
        base, key, model = planner.server()
    except (OSError, ValueError, RuntimeError) as e:
        print(f"언어 모델 서버를 찾지 못했습니다 ({e}). bash llm/serve.sh start")
        return 2
    reg = json.loads((HERE / "models.json").read_text(encoding="utf-8"))["models"].get(model, {})
    off, on = reg.get("think_off", {}), reg.get("think_on", {})
    print(f"모델 {model}  ({base})")
    try:
        urllib.request.urlopen(urllib.request.Request(base + "/models"), timeout=5)
        check("열쇠 없이는 쓸 수 없다", False, "열쇠 없이도 응답했다")
    except urllib.error.HTTPError as e:
        check("열쇠 없이는 쓸 수 없다", e.code == 401, f"HTTP {e.code}")
    except OSError as e:
        check("서버가 응답한다", False, str(e))
        return 1
    r = planner.ask(base, key, model, [{"role": "user", "content": "서강대학교는 어느 도시에 있나요? 한 문장으로 답하세요."}], off, max_tokens=300, schema=None)
    check("한국어로 답한다", "서울" in r["content"], f"{r['seconds']}초: {r['content'].strip()[:60]}")
    odd = {"type": "object", "properties": {"zz": {"type": "integer"}}, "required": ["zz"], "additionalProperties": False}
    g = scene_graph.load("corridor_1")
    msgs = planner.messages(scene_graph.llm_view(g), "1014호에 물건을 가져다 두고 와")
    for name, extra, n in (("생각 과정을 껐을 때", off, 200), ("생각 과정을 켰을 때", on, 4000)):
        r = planner.ask(base, key, model, msgs, extra, max_tokens=n, schema=odd)
        try:
            ok = set(json.loads(r["content"])) == {"zz"}
        except ValueError:
            ok = False
        check(f"답의 모양을 서버가 강제한다 ({name})", ok, f"{r['seconds']}초: {r['content'].strip()[:40]!r}")
    for name, think in (("생각 과정 없이", False), ("생각 과정을 켜고", True)):
        r = planner.plan("1014호에 물건을 가져다 두고 와", think=think, graph=g)
        p = r["plan"] or {}
        tg = [s.get("target") for s in p.get("steps", []) if s.get("skill") == "goto"]
        sk = [s.get("skill") for s in p.get("steps", [])]
        ok = bool(p.get("feasible")) and tg == ["P2", "P1"] and sk[:1] == ["wait_load"] and "wait_unload" in sk and not r["problems"]
        tps = r["usage"].get("completion_tokens", 0) / r["seconds"] if r["seconds"] else 0
        check(f"'1014호에 물건을 가져다 두고 와' 를 옳은 계획으로 바꾼다 ({name})", ok,
              f"{r['seconds']}초, 초당 {tps:.0f} 토큰, 동작 {sk}" + (f", 문제: {r['problems'][:2]}" if r["problems"] else ""))
    print(f"\n결과: {sum(results)}/{len(results)} 통과")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
