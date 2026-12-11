#!/usr/bin/env python3
"""말 → 계획만 여러 번 재 본다 (주행하지 않는다. 서버에서 실행, 언어 모델이 켜져 있어야 한다).

    python3 exp/plan_bench.py [--think] [--reps 2] [--out exp/out/r2_plan]

왕복 심부름을 뜻하는 말 스무 가지(높임말, 줄인 말, 숫자를 글로 적은 말, 오타, 영어)를 지금 켜져 있는 모델에 주고
  - 계획이 검사기를 통과하는가 (없는 지점, 이어지지 않은 길, 싣지 않고 내리기 등)
  - 계획이 심부름을 끝까지 담았는가 (1015호에서 싣기 → 1014호에서 내리기 → 1015호로 돌아오기)
  - 응답 시간 (첫 토큰까지, 전체)
을 잰다. 온도가 0 이라 같은 말에는 같은 답이 나온다: 반복은 응답 시간의 흔들림을 보려는 것이고, 정확도는 말의 가짓수로 본다.
결과는 out/모델.json 에 남는다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "llm"))
import planner  # noqa: E402
from planner import scene_graph  # noqa: E402

SAYINGS = [     # (이름, 말, 비고). 앞의 열 개는 주행 실험 e1 과 같다
    ("a", "1014호에 물건을 가져다 두고 와", ""),
    ("b", "이 서류 1014호에 전해 주고 돌아와", ""),
    ("c", "1014호에 이것 좀 갖다 놓고 와", ""),
    ("d", "이거 1014호에 배달하고 복귀해", ""),
    ("e", "1014호 연구실에 택배 좀 전달하고 다시 와 줘", ""),
    ("f", "1014에 커피 갖다 주고 와", "호를 뺐다"),
    ("g", "1014호 가서 이 USB 전해 주고 여기로 돌아와", ""),
    ("h", "이 책 1014호에 가져다 놓고 원래 자리로 와", ""),
    ("i", "천십사 호에 이것 좀 갖다주고 와", "숫자를 글로"),
    ("j", "Please deliver this to room 1014 and come back.", "영어"),
    ("k", "1014호에 이 물건 놓고 와 줄래?", "묻는 말투"),
    ("l", "이 서류 봉투 1014호에 전달 후 복귀", "줄인 말"),
    ("m", "1014호 좀 다녀와. 이거 주고 오면 돼.", "두 문장"),
    ("n", "이 샘플 1014호 연구실에 넘겨주고 돌아오세요", "높임말"),
    ("o", "1014호에 물건 갇다 두고 와", "오타"),
    ("p", "돌아오는 건 1014호에 이걸 내려놓은 다음에 해", "순서를 뒤집어 말함"),
    ("q", "여기 있는 이 상자 1014호로 옮기고 다시 이리 와", ""),
    ("r", "1014호에 계신 분께 이것 좀 전해 드리고 오렴", ""),
    ("s", "천십사호에 서류 좀 가져다 드리고 돌아와", "숫자를 글로"),
    ("t", "Take this package to 1014 and return here.", "영어"),
]


def round_trip_ok(p):
    """계획이 왕복 심부름을 끝까지 담았는가: P1 에서 싣고, P2 로 가서 내리고, P1 로 돌아온다."""
    if not p or not p.get("feasible"):
        return False
    at, loaded, delivered = "P1", False, False
    for s in p.get("steps", []):
        k = s.get("skill")
        if k == "goto":
            at = s.get("target")
        elif k == "wait_load" and at == "P1":
            loaded = True
        elif k == "wait_unload" and at == "P2" and loaded:
            delivered = True
    return bool(loaded and delivered and at == "P1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "out" / "r2_plan"))
    a = ap.parse_args()
    _base, _key, model = planner.server()
    label = model + ("_think" if a.think else "")
    graph = scene_graph.load("corridor_1")
    state = {"robot": {"at": "P1", "carrying": None}}
    planner.plan("안녕", graph=graph, state=state, think=a.think, stream=True)        # 첫 호출은 서버가 데워지는 시간이 섞인다: 재지 않는다
    rows = []
    for name, say, note in SAYINGS:
        for rep in range(1, a.reps + 1):
            t0 = time.time()
            try:
                r = planner.plan(say, graph=graph, state=state, think=a.think, stream=True)
            except Exception as e:
                rows.append({"id": name, "say": say, "note": note, "rep": rep, "error": f"{type(e).__name__}: {e}", "valid": False, "complete": False,
                             "seconds": round(time.time() - t0, 2)})
                continue
            p = r["plan"]
            rows.append({"id": name, "say": say, "note": note, "rep": rep, "valid": p is not None and not r["problems"], "problems": r["problems"],
                         "complete": p is not None and not r["problems"] and round_trip_ok(p), "feasible": (p or {}).get("feasible"),
                         "intent": (p or {}).get("intent"), "ask_user": (p or {}).get("ask_user"), "reason": (p or {}).get("reason"),
                         "steps": [[s.get("skill"), s.get("target") or s.get("item") or "", s.get("route")] for s in (p or {}).get("steps", [])],
                         "seconds": r["seconds"], "first": r.get("first"), "first_content": r.get("first_content"),
                         "completion_tokens": r["usage"].get("completion_tokens"), "prompt_tokens": r["usage"].get("prompt_tokens"),
                         "thinking_chars": len(r.get("reasoning") or "")})
            x = rows[-1]
            print(f"  {name}#{rep} {'○' if x['complete'] else ('△' if x['valid'] else '✕')} {x['seconds']:5.1f}초  {say}"
                  + ("" if x["complete"] else f"   → {x.get('ask_user') or x.get('problems') or x.get('reason')}"), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    firsts = [r for r in rows if r["rep"] == 1]
    secs = sorted(r["seconds"] for r in rows if "error" not in r)
    summary = {"model": label, "sayings": len(firsts), "complete": sum(r["complete"] for r in firsts), "valid": sum(r["valid"] for r in firsts),
               "median_s": secs[len(secs) // 2] if secs else None, "max_s": secs[-1] if secs else None, "min_s": secs[0] if secs else None,
               "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"{label}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{label}: 끝까지 담은 계획 {summary['complete']}/{summary['sayings']}, 응답 중앙값 {summary['median_s']}초 (최대 {summary['max_s']}초)  → {out / (label + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
