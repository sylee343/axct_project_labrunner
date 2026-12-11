#!/usr/bin/env python3
"""지도 위의 위치 추정: 라이다 한 바퀴와 바퀴 기록(odom)으로 로봇의 자리를 따라간다 (실제 주행용. numpy 만 쓴다).

시뮬레이션 실험에서는 시뮬레이터가 로봇의 참 위치를 주었다. 실제 로봇에는 그것이 없다: 바퀴 기록은 조금씩 어긋나므로 라이다로 바로잡는다.
방법은 단순하다 (지도에 맞춰 보기).
  1. 지난 자리에 바퀴 기록이 말하는 움직임을 더해 지금 자리를 어림한다.
  2. 그 둘레의 자리들(±4 cm, ±2°. 그다음 더 촘촘히)에 라이다 점을 놓아 보고, 점들이 지도의 벽에 가장 잘 붙는 자리를 고른다.
     벽에서 10 cm 넘게 떨어진 점(지도에 없는 물체, 사람)은 어느 자리에서나 같은 값으로 쳐서 자리 고르기에 끼어들지 못하게 한다.
     복도처럼 한 방향으로 단서가 없을 때는 어림한 자리에서 멀어질수록 조금씩 깎아, 바퀴 기록을 따르게 한다.
  3. 벽에 붙은 점의 비율이 낮으면(가려졌거나 자리를 잃었다) 그 바퀴의 라이다는 쓰지 않고 바퀴 기록만 따른다. 이어지면 lost 로 알린다.
지도는 트윈의 고정물 지도(exp/world.py 의 StaticMap)를 쓴다: 계획과 scene graph 가 쓰는 좌표 그대로다.

라이다가 한 바퀴 도는 0.1초 동안 로봇이 움직인 만큼 점이 어긋난다 (제자리에서 초당 0.8 rad 로 돌면 처음 점과 끝 점이 4.6° 어긋난다).
deskew() 가 바퀴 기록의 속도로 그것을 편다: 문틀 같은 좁은 곳에서 어긋난 벽 점이 '지도에 없는 물체'로 잡히는 것을 막는다.

시험:  python exp/localize.py [--work mapping/work/corridor_1_261130_160117] [--map maps/corridor_1]
       2026-11-30 의 실제 주행 기록(라이다 3,799바퀴, 30 m)을 처음 자리만 알려 주고 따라가게 해서, 지도를 만들 때의 경로(path.csv)와 견준다.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIDAR_X = -0.032             # 로봇 중심에서 라이다까지 (m). exp/world.py 와 같다
TRUNC = 0.10                 # 벽에서 이보다 먼 점은 이 값으로 친다 (m)
INLIER = 0.08                # 벽에서 이 안에 있는 점을 '벽에 붙은 점'으로 센다 (m)
SCAN_S = 0.1                 # 라이다가 한 바퀴 도는 시간 (초)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def deskew(ranges, v, w, scan_s=SCAN_S):
    """한 바퀴 도는 동안의 움직임(v m/s, w rad/s)을 펴서, 바퀴가 끝난 때의 로봇 자리에서 본 것처럼 다시 나눈다. 같은 칸 수의 거리 배열을 준다 (값이 없는 칸은 0).
    라이다는 0번 칸부터 차례로 재고, 마지막 칸을 잴 때가 '지금'이라고 본다."""
    r = np.asarray(ranges, float)
    n = len(r)
    ok = np.isfinite(r) & (r > 0.05)
    if abs(v) < 0.01 and abs(w) < 0.05:
        return np.where(ok, r, 0.0)
    i = np.nonzero(ok)[0]
    dt = (n - 1 - i) / n * scan_s                              # 그 칸을 잰 뒤 지금까지 지난 시간
    a = i * (2 * math.pi / n)
    x, y = LIDAR_X + r[i] * np.cos(a), r[i] * np.sin(a)        # 잴 때의 로봇 좌표
    th = -w * dt                                               # 그 뒤 로봇이 돈 만큼 거꾸로 돌리고, 나아간 만큼 뒤로 민다
    c, s = np.cos(th), np.sin(th)
    x2, y2 = c * x - s * y - v * dt, s * x + c * y
    lx, ly = x2 - LIDAR_X, y2
    r2 = np.hypot(lx, ly)
    k = np.round(np.mod(np.arctan2(ly, lx), 2 * math.pi) / (2 * math.pi / n)).astype(int) % n
    out = np.zeros(n)
    order = np.argsort(-r2)                                    # 같은 칸에 둘이 들면 가까운 것을 남긴다
    out[k[order]] = r2[order]
    return out


class Localizer:
    def __init__(self, smap, pose, max_range=8.0):
        self.smap, self.max_range = smap, max_range
        self.pose = np.array(pose, float)                      # x, y, yaw (지도 좌표)
        self.odom = None                                       # 지난 바퀴 때의 바퀴 기록 (x, y, yaw)
        self.low = 0                                           # 벽에 붙은 점이 적었던 바퀴가 이어진 수
        self.quality = {"inliers": 1.0, "residual": 0.0, "used": True, "lost": False}

    def points(self, ranges, every=2):
        r = np.asarray(ranges, float)
        idx = np.nonzero(np.isfinite(r) & (r > 0.12) & (r < self.max_range))[0][::every]
        a = idx * (2 * math.pi / len(r))
        return np.stack([LIDAR_X + r[idx] * np.cos(a), r[idx] * np.sin(a)], axis=1)        # 로봇 좌표

    def score(self, pts, poses):
        """자리 후보들(M×3)에 점들(N×2)을 놓았을 때 벽까지의 거리 (M×N)."""
        c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
        x = poses[:, 0][:, None] + c * pts[None, :, 0] - s * pts[None, :, 1]
        y = poses[:, 1][:, None] + s * pts[None, :, 0] + c * pts[None, :, 1]
        return self.smap.clear(x, y)

    def search(self, pts, center, d_xy, d_th, steps=2, w_xy=0.05, w_th=0.02):
        """center 둘레의 격자에서 가장 잘 맞는 자리. 어림에서 멀어지는 만큼 조금 깎는다 (단서가 없는 방향으로 흘러가지 않게)."""
        k = np.arange(-steps, steps + 1)
        gx, gy, gt = np.meshgrid(k * d_xy, k * d_xy, k * d_th, indexing="ij")
        off = np.stack([gx.ravel(), gy.ravel(), gt.ravel()], axis=1)
        d = self.score(pts, center[None, :] + off)
        cost = (np.minimum(d, TRUNC) ** 2).mean(axis=1) + w_xy * (off[:, 0] ** 2 + off[:, 1] ** 2) + w_th * off[:, 2] ** 2
        return center + off[int(cost.argmin())]

    def locate(self, ranges, span=0.6, turn=math.radians(25)):
        """처음 한 번: 알려 준 자리 둘레를 넓게 찾아 맞춘다 (로봇을 손으로 놓은 자리는 몇십 cm, 몇 도쯤 어긋난다)."""
        pts = self.points(ranges, every=3)
        if len(pts) < 20:
            return self.pose
        best = self.pose.copy()
        for d_xy, d_th, steps in ((span / 5, turn / 5, 5), (0.04, math.radians(1.5), 3), (0.02, math.radians(1.0), 2), (0.005, math.radians(0.25), 2)):
            best = self.search(pts, best, d_xy, d_th, steps, w_xy=0.0, w_th=0.0)
        self.pose = best
        d = self.score(self.points(ranges), self.pose[None, :])[0]
        self.quality = {"inliers": round(float((d < INLIER).mean()), 3), "residual": round(float(np.median(d)), 3), "used": True, "lost": False}
        return self.pose

    def locate_best(self, ranges, candidates, **kw):
        """처음 자리의 후보가 여럿일 때 (지난 심부름이 끝난 자리, 지점에 놓았을 때의 기본 방향, 방향만 돌린 것들): 후보마다 맞춰 보고
        벽에 가장 잘 붙는 것을 고른다. 비슷하면(3% 안) 앞에 적은 후보를 고른다. (해 본 것들, 고른 번호) 를 준다.
        복도는 앞뒤가 비슷해서 방향을 180도 틀리게 알려 주면 locate 하나로는 뒤집힌 채 1 m 쯤 어긋난 자리에 맞는다 (2026-12-09 의 실제 주행에서 그랬다)."""
        tries = []
        for c in candidates:
            self.pose = np.array(c, float)
            self.quality = {"inliers": 0.0, "residual": None, "used": True, "lost": False}
            pose = self.locate(ranges, **kw).copy()
            tries.append({"told": [round(float(v), 3) for v in c], "pose": pose, "quality": dict(self.quality), "inliers": self.quality["inliers"]})
        top = max(t["inliers"] for t in tries)
        pick = next(i for i, t in enumerate(tries) if t["inliers"] >= top - 0.03)
        self.pose, self.quality = tries[pick]["pose"].copy(), dict(tries[pick]["quality"])
        self.pose[2] = wrap(self.pose[2])
        return tries, pick

    def update(self, ranges, odom):
        """라이다 한 바퀴(움직임을 편 것)와 그때의 바퀴 기록 (x, y, yaw) 으로 자리를 고친다. 지금 자리 (x, y, yaw) 를 준다."""
        odom = np.array(odom, float)
        if self.odom is not None:                              # 1. 바퀴 기록이 말하는 움직임을 더한다
            dx, dy = odom[:2] - self.odom[:2]
            c, s = math.cos(-self.odom[2]), math.sin(-self.odom[2])
            fx, fy = c * dx - s * dy, s * dx + c * dy          # 지난 로봇 좌표에서 본 움직임
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            self.pose = self.pose + np.array([c * fx - s * fy, s * fx + c * fy, wrap(odom[2] - self.odom[2])])
        self.odom = odom
        pts = self.points(ranges)
        if len(pts) < 30:
            self.low += 1
            self.quality = {"inliers": 0.0, "residual": None, "used": False, "lost": self.low >= 15}
            return self.pose
        best = self.search(pts, self.pose, 0.02, math.radians(1.0))            # 2. 둘레에서 가장 잘 맞는 자리
        best = self.search(pts, best, 0.005, math.radians(0.25))
        d = self.score(pts, best[None, :])[0]
        inl = float((d < INLIER).mean())
        used = inl >= 0.35                                     # 3. 벽에 붙은 점이 너무 적으면 이번 라이다는 믿지 않는다
        if used:
            self.pose = best
            self.low = 0
        else:
            self.low += 1
        self.pose[2] = wrap(self.pose[2])
        self.quality = {"inliers": round(inl, 3), "residual": round(float(np.median(d)), 3), "used": used, "lost": self.low >= 15}
        return self.pose


def main():
    ap = argparse.ArgumentParser(description="실제 주행 기록으로 위치 추정을 시험한다")
    ap.add_argument("--work", default=str(HERE.parent / "mapping" / "work" / "corridor_1_261130_160117"))
    ap.add_argument("--map", default=str(HERE.parent / "maps" / "corridor_1"))
    ap.add_argument("--site", default="corridor_1")
    ap.add_argument("--start-error", default="0.25,-0.2,12", help="처음 자리를 일부러 어긋나게 준다: x(m), y(m), 방향(도)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import world
    smap = world.StaticMap(json.loads((HERE.parent / "twin" / "sites" / a.site / "model.json").read_text(encoding="utf-8")))
    scans = np.load(Path(a.work) / "scans.npz")
    odom = np.load(Path(a.work) / "odom.npz")["odom"]          # t, x, y, yaw, v, w
    ref = np.loadtxt(Path(a.map) / "path.csv", delimiter=",", skiprows=1)        # t, x, y, yaw, score: 지도를 만들 때의 경로
    ex, ey, eth = (float(v) for v in a.start_error.split(","))
    loc = Localizer(smap, [ref[0, 1] + ex, ref[0, 2] + ey, ref[0, 3] + math.radians(eth)])
    est, qual, novel = [], [], []
    for i, t in enumerate(scans["t"]):
        j = min(int(np.searchsorted(odom[:, 0], t)), len(odom) - 1)
        r = deskew(scans["r"][i], odom[j, 4], odom[j, 5])
        if i == 0:
            loc.locate(r)
            loc.odom = odom[j, 1:4].copy()
        else:
            loc.update(r, odom[j, 1:4])
        est.append(loc.pose.copy())
        qual.append(loc.quality["inliers"])
        px, py, _idx = world.scan_points({"pose": loc.pose.tolist(), "ranges": r.tolist()})
        novel.append(int((smap.clear(px, py) > world.NOVEL).sum()))
    est = np.array(est)
    k = min(len(est), len(ref))
    err = np.hypot(est[:k, 0] - ref[:k, 1], est[:k, 1] - ref[:k, 2])
    eyaw = np.abs(np.degrees(wrap(est[:k, 2] - ref[:k, 3])))
    odo = odom[np.clip(np.searchsorted(odom[:, 0], scans["t"][:k]), 0, len(odom) - 1), 1:4]
    c, s = math.cos(ref[0, 3] - odo[0, 2]), math.sin(ref[0, 3] - odo[0, 2])
    ox = ref[0, 1] + c * (odo[:, 0] - odo[0, 0]) - s * (odo[:, 1] - odo[0, 1])
    oy = ref[0, 2] + s * (odo[:, 0] - odo[0, 0]) + c * (odo[:, 1] - odo[0, 1])
    oerr = np.hypot(ox - ref[:k, 1], oy - ref[:k, 2])
    out = {"scans": int(k), "start_error": [ex, ey, eth], "after_locate_m": round(float(err[0]), 3), "after_locate_deg": round(float(eyaw[0]), 2),
           "error_m": {"median": round(float(np.median(err)), 3), "p95": round(float(np.percentile(err, 95)), 3), "max": round(float(err.max()), 3)},
           "error_deg": {"median": round(float(np.median(eyaw)), 2), "p95": round(float(np.percentile(eyaw, 95)), 2), "max": round(float(eyaw.max()), 2)},
           "odom_only_error_m": {"median": round(float(np.median(oerr)), 3), "max": round(float(oerr.max()), 3)},
           "inliers": {"median": round(float(np.median(qual)), 3), "min": round(float(min(qual)), 3), "below_0.35": int((np.array(qual) < 0.35).sum())},
           "novel_points_per_scan": {"median": float(np.median(novel)), "p95": float(np.percentile(novel, 95)), "max": int(max(novel))}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.out:
        np.savez(a.out, est=est, ref=ref[:k], err=err, qual=np.array(qual), novel=np.array(novel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
