#!/usr/bin/env python3
"""3차 실험: 지금 켜져 있는 언어 모델 서버에 문제 세트를 물어 응답 시간과 성공률을 잰다 (주행하지 않는다. 서버에서 실행).

    python3 exp/accel_bench.py [--label 이름] [--kinds repair,continue,plan_mem,plan] [--limit N] [--format full|lean|mini] [--think]
                               [--cases exp/cases_r3.json] [--out exp/out/r3]

문제 세트는 exp/gen_r3.py 가 만든다 (길 고치기 128, 남은 일 다시 계획 47, 기억이 있는 새 명령 73, 말 → 계획 20).
문제마다 실행기(exp/executor.py)와 같은 순서로 묻는다: 한 번 묻고, 답이 검사에 걸리면 걸린 점을 알려 주고 한 번 더 묻는다.
재는 것
  응답 시간   first(첫 토큰까지), seconds(답 전체), retry_seconds(고쳐 물은 것), 낸 토큰 수, 초당 토큰 수
  성공        ok_first(처음 답이 옳다), ok_final(고쳐 물은 뒤까지 옳다)
              repair: 검사 통과 + 지날 수 있는 가장 넓은 쪽으로 감 (지날 곳이 없으면 못 간다고 함). 상황 판단(서 있음/움직임, 갈 수 있음)은 따로 적는다
              continue: 검사 통과 + 남은 동작을 그대로 담음.   plan_mem, plan: 검사 통과 + 목표를 이룸 (갈 길이 없으면 못 간다고 함)
온도가 0 이라 같은 문제에는 같은 답이 나온다: 문제마다 한 번 묻는다. 결과는 out/이름.json.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "llm"))
import planner  # noqa: E402

KINDS = ("repair", "continue", "plan_mem", "plan")


def lanes_in(route, sides):
    return [s["side"] for s in sides if s["a"] in (route or []) and s["b"] in (route or [])]


def goal_ok(p, state, goal):
    """계획을 따라가 보아 목표를 이루는가."""
    if goal.get("expect") == "refused":
        return not p.get("feasible")
    if not p.get("feasible"):
        return False
    at, carrying, arrivals, handoffs = state["robot"]["at"], state["robot"].get("carrying"), [], []
    for s in p.get("steps", []):
        if s.get("skill") == "goto":
            at = s.get("target")
            arrivals.append(at)
        elif s.get("skill") in ("wait_load", "wait_unload"):
            handoffs.append((s["skill"], at))
    ok = at == goal.get("end_at", at)
    if goal.get("unload_at"):
        ok = ok and ("wait_unload", goal["unload_at"]) in handoffs
    if goal.get("load_at") and not carrying:
        ok = ok and ("wait_load", goal["load_at"]) in handoffs
    if goal.get("visit"):
        it = iter(arrivals)
        ok = ok and all(any(a == v for a in it) for v in goal["visit"])
    return bool(ok)


def score(c, r, needs_width):
    """답 하나를 채점한다."""
    p = r["plan"] if isinstance(r["plan"], dict) else {}
    valid = r["plan"] is not None and not r["problems"]
    k = c["kind"]
    if k == "repair":
        s = c["summary"]
        via = lanes_in(p.get("route"), s["sides"])
        side_ok = (bool(via) and via[0] in s["acceptable"]) if s["best"] else (p.get("feasible") is False)
        truth_pass = sorted(x for sd in s["sides"] if sd["width"] >= needs_width for x in (sd["a"], sd["b"]))
        out = {"valid": valid, "side_ok": bool(side_ok), "ok": valid and bool(side_ok), "via": via[0] if via else None,
               "situation_ok": p.get("situation") == ("moving_obstacle" if s["moving"] else "static_obstacle"),
               "feasible_ok": p.get("feasible") is bool(s["best"]), "answer": p.get("route")}
        if p.get("passable") is not None:
            out["passable_ok"] = sorted(p.get("passable") or []) == truth_pass
        return out
    if k == "continue":
        i = c["input"]
        want = [(s.get("skill"), s.get("target")) for s in i["steps"]]
        got = [(s.get("skill"), s.get("target")) for s in p.get("steps", [])]
        feas = (c.get("expect") or {}).get("feasible", True)
        ok = valid and (got == want and bool(p.get("feasible")) if feas else not p.get("feasible"))
        return {"valid": valid, "complete": got == want, "ok": bool(ok), "answer": [s.get("route") for s in p.get("steps", []) if s.get("skill") == "goto"]}
    g = goal_ok(p, c["input"]["state"], c["goal"]) if valid else False
    return {"valid": valid, "goal_ok": bool(g), "ok": bool(valid and g),
            "answer": [s.get("route") for s in p.get("steps", []) if s.get("skill") == "goto"] or (p.get("reason") or "")[:80]}


def ask(c, think, fmt, msgs=None, view="std"):
    i, k = c["input"], c["kind"]
    if k == "repair":
        return planner.repair(i["graph"], i["state"], i["target"], c["summary"]["event"], going=i["going"], think=think, msgs=msgs, fmt=fmt, view=view)
    if k == "continue":
        return planner.cont(i["command"], i["graph"], i["state"], i["done"], planner.rest_lines(i["steps"], len(i["done"]) + 1, in_progress=False),
                            c["changes"], think=think, msgs=msgs, steps=i["steps"])
    return planner.plan(i["command"], graph=i["graph"], state=i["state"], think=think, stream=True, msgs=msgs, remembered=(k == "plan_mem"))


def metrics(base, key):
    """서버의 계수기 가운데 speculative decoding 과 토큰 수에 관한 것 (없으면 빈 사전)."""
    try:
        req = urllib.request.Request(base.rsplit("/v1", 1)[0] + "/metrics", headers={"Authorization": f"Bearer {key}"})
        text = urllib.request.urlopen(req, timeout=5).read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, val = line.rpartition(" ")
        if "spec_decode" in name or name.startswith(("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:prefix_cache", "vllm:prompt_tokens_cached")):
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def summarize(rows):
    out = {}
    for k in KINDS:
        r = [x for x in rows if x["kind"] == k]
        if not r:
            continue
        good = [x for x in r if "error" not in x]
        sec = [x["seconds"] for x in good]
        tot = [x["total_seconds"] for x in good]
        rate = [(x["completion_tokens"] - 1) / (x["seconds"] - x["first"]) for x in good if x.get("first") is not None and x.get("completion_tokens", 0) > 3 and x["seconds"] > x["first"]]
        s = {"n": len(r), "errors": len(r) - len(good), "ok_first": sum(x["ok"] for x in good), "ok_final": sum(x["ok_final"] for x in good), "retries": sum(1 for x in good if x.get("retried")),
             "median_s": round(statistics.median(sec), 3) if sec else None, "mean_s": round(statistics.mean(sec), 3) if sec else None, "p90_s": pct(sec, 0.9), "max_s": max(sec) if sec else None,
             "median_total_s": round(statistics.median(tot), 3) if tot else None, "mean_total_s": round(statistics.mean(tot), 3) if tot else None, "p90_total_s": pct(tot, 0.9),
             "median_first_s": round(statistics.median([x["first"] for x in good if x.get("first") is not None] or [0]), 3),
             "median_tokens": statistics.median([x["completion_tokens"] for x in good if x.get("completion_tokens")] or [0]),
             "median_prompt_tokens": statistics.median([x["prompt_tokens"] for x in good if x.get("prompt_tokens")] or [0]),
             "tokens_per_s": round(statistics.median(rate), 1) if rate else None}
        if k == "repair":
            s.update(situation_ok=sum(x.get("situation_ok", False) for x in good), feasible_ok=sum(x.get("feasible_ok", False) for x in good),
                     side_ok=sum(x.get("side_ok", False) for x in good), valid=sum(x.get("valid", False) for x in good))
            pas = [x["passable_ok"] for x in good if "passable_ok" in x]
            if pas:
                s["passable_ok"] = sum(pas)
        out[k] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(HERE / "cases_r3.json"))
    ap.add_argument("--label", default="")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--limit", type=int, default=0, help="종류마다 앞에서부터 이만큼만 (0 이면 모두)")
    ap.add_argument("--every", type=int, default=1, help="종류마다 이 간격으로 골라 묻는다 (빨리 훑어볼 때)")
    ap.add_argument("--format", default="full", choices=tuple(planner.REPAIR_FORMATS))
    ap.add_argument("--view", default="std", choices=("std", "compact"), help="길 고치기에 넣는 scene graph 의 모양")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--out", default=str(HERE / "out" / "r3"))
    a = ap.parse_args()
    base, key, model = planner.server()
    label = a.label or (model + ("" if a.format == "full" else f"+{a.format}") + ("_think" if a.think else ""))
    if a.view == "compact" and "+cv" not in label:              # 넣는 글을 줄인 것은 이름에 +cv 를 붙여 따로 남긴다
        label += "+cv"
    data = json.loads(Path(a.cases).read_text(encoding="utf-8"))
    nw = data["needs_width_m"]
    todo = []
    for k in a.kinds.split(","):
        cs = [c for c in data["cases"] if c["kind"] == k][::a.every]
        todo += cs[:a.limit] if a.limit else cs
    for k in a.kinds.split(","):                               # 데운다 (재지 않는다): 종류마다 맨 뒤의 문제로 한 번씩
        last = [c for c in data["cases"] if c["kind"] == k]
        if last:
            try:
                ask(last[-1], a.think, a.format, view=a.view)
            except Exception as e:
                sys.exit(f"서버가 답하지 않습니다: {type(e).__name__}: {e}")
    m0 = metrics(base, key)
    rows, t_start = [], time.time()
    for n, c in enumerate(todo, 1):
        try:
            r = ask(c, a.think, a.format, view=a.view)
            row = dict(score(c, r, nw), id=c["id"], kind=c["kind"], group=c.get("group"), seconds=r["seconds"], first=r.get("first"), problems=r["problems"],
                       completion_tokens=r["usage"].get("completion_tokens"), prompt_tokens=r["usage"].get("prompt_tokens"), content=r["content"],
                       thinking_chars=len(r.get("reasoning") or ""), retried=False, retry_seconds=0.0, tidied=bool(r.get("tidied")))
            row["ok_final"] = row["ok"]
            if r["problems"] and r["plan"] is not None and r["messages"]:          # 실행기와 같이: 걸린 점을 알려 주고 한 번 더 묻는다
                r2 = ask(c, a.think, a.format, msgs=planner.retry_messages(r["messages"], r["content"], r["problems"]), view=a.view)
                s2 = score(c, r2, nw)
                row.update(retried=True, retry_seconds=r2["seconds"], ok_final=s2["ok"], retry_problems=r2["problems"], retry_answer=s2["answer"],
                           retry_tokens=r2["usage"].get("completion_tokens"))
            row["total_seconds"] = round(row["seconds"] + row["retry_seconds"], 2)
        except Exception as e:
            row = {"id": c["id"], "kind": c["kind"], "group": c.get("group"), "ok": False, "ok_final": False, "valid": False, "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        mark = "○" if row["ok"] else ("△" if row["ok_final"] else "✕")
        print(f"  {n:3d}/{len(todo)} {c['id'][:40]:40s} {mark} " + (f"{row['seconds']:5.2f}초 {row.get('completion_tokens') or 0:4d}토큰  {str(row['answer'])[:70]}"
              + (f"  ← {row['problems'][0][:60]}" if row["problems"] else "") if "error" not in row else row["error"]), flush=True)
    m1 = metrics(base, key)
    delta = {k: round(m1[k] - m0.get(k, 0.0), 1) for k in m1 if m1[k] != m0.get(k, 0.0)}
    summary = summarize(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps({"label": label, "model": model, "format": a.format, "view": a.view, "think": a.think, "entry": planner.model_entry(model),
                                                   "when": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(time.time() - t_start, 1), "cases": a.cases,
                                                   "rules": planner.RULES_VERSION, "summary": summary, "server_metrics": delta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, s in summary.items():
        print(f"{label:28s} {k:9s} 처음 {s['ok_first']:3d}/{s['n']:3d}  고쳐 물은 뒤 {s['ok_final']:3d}/{s['n']:3d}  중앙값 {s['median_s']}초 (고쳐 묻기까지 평균 {s['mean_total_s']}초)  "
              f"첫 토큰 {s['median_first_s']}초  토큰 {s['median_tokens']:.0f}개  초당 {s['tokens_per_s']}")
    spec = {k.split("{")[0].replace("vllm:spec_decode_", ""): v for k, v in delta.items() if "spec_decode" in k and "per_pos" not in k}
    if spec:
        print(f"{label:28s} speculative: {spec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
