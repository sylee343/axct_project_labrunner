#!/usr/bin/env python3
"""언어 모델 서버를 켠 뒤 한 번 돌려 데운다 (서버에서 실행. 표준 라이브러리만 쓴다).

    python3 exp/warm_llm.py [--n 16] [--format full|lean|slim|mini] [--view std|compact]

문제 세트(exp/cases_r3.json)에서 종류마다 몇 개씩 골라 지금 켜져 있는 모델에 묻는다. 답은 쓰지 않는다. 데우는 까닭은 둘이다.
  - 첫 호출은 느리다 (서버가 처음 쓰는 길이의 계산을 준비한다).
  - suffix decoding 을 켠 서버는 앞선 답에서 이어질 토큰을 찾아 미리 쓴다: 막 켠 서버에는 앞선 답이 없어 느리고(3차 실험에서 첫 답은 초당 104토큰),
    열 번쯤 답하고 나면 제 속도가 난다 (초당 220토큰). 주행 전에 미리 답하게 해 두면 첫 길 고치기부터 빠르다.
모양(--format, --view)은 주행에서 쓸 것과 같게 준다 (환경 변수 LABRUNNER_REPAIR_FORMAT, LABRUNNER_REPAIR_VIEW 가 기본값이다).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import accel_bench  # noqa: E402
from accel_bench import planner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16, help="길 고치기 문제의 수 (나머지 종류는 그 절반씩. 종류마다 다섯 번쯤 답해야 제 속도가 난다)")
    ap.add_argument("--format", default=planner.REPAIR_FORMAT, choices=tuple(planner.REPAIR_FORMATS))
    ap.add_argument("--view", default=planner.REPAIR_VIEW, choices=("std", "compact"))
    ap.add_argument("--cases", default=str(HERE / "cases_r3.json"))
    a = ap.parse_args()
    _base, _key, model = planner.server()
    cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))["cases"]
    todo = []
    for kind, n in (("plan", max(2, a.n // 2)), ("repair", a.n), ("continue", max(2, a.n // 2)), ("plan_mem", max(2, a.n // 2)), ("repair", 2)):
        cs = [c for c in cases if c["kind"] == kind]
        todo += cs[::max(1, len(cs) // n)][:n]
    t0 = time.time()
    secs = {}
    for c in todo:
        try:
            r = accel_bench.ask(c, False, a.format, view=a.view)
            secs.setdefault(c["kind"], []).append(r["seconds"])
        except Exception as e:
            sys.exit(f"서버가 답하지 않습니다: {type(e).__name__}: {e}")
    print(f"{model} 을 데웠습니다 ({len(todo)}번 물음, {time.time() - t0:.0f}초). 길 고치기 응답 시간: 처음 {secs['repair'][0]:.2f}초 → 끝 {secs['repair'][-1]:.2f}초")
    return 0


if __name__ == "__main__":
    sys.exit(main())
