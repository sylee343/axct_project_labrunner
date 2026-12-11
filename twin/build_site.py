#!/usr/bin/env python3
"""구조 모델(site.json)로 Isaac Sim 용 환경(USD)을 만든다. 실행은 build_site.sh 가 한다.

    bash twin/build_site.sh corridor_1          (= axct_project 의 python 으로  build_site.py twin/sites/corridor_1)

읽는 것
  twin/sites/이름/site.json    벽면, 문, 방을 건물 축에 맞춘 좌표로 적은 파일 (사람이 고친다. 형식은 그 파일의 note 참고)
  site.json 의 "map" 폴더      지도(map.pgm, map.yaml), 표시(tags.json), 경로(path.csv)
  mapping/work/지도이름_*/     그 지도를 만들 때의 라이다 기록(scans.npz). 없으면 사람 걸러 내기와 라이다 비교를 건너뛴다

만드는 것 (twin/sites/이름/)
  site.usda       환경. 벽 높이 그대로 (기본 2.6 m)
  site_cut.usda   같은 환경에서 벽을 낮게 자른 것 (기본 0.6 m). 위에서 안이 보여 웹 화면에 쓴다
  model.json      같은 내용을 상자 목록으로 적은 것 (시뮬레이터의 2D 지도, 순찰 경로, 검사에 쓴다)
  scene_graph.json, scene_graph_llm.json, scene_graph.usda, scene_graph.png
                  3D scene graph (twin/scene_graph.py 가 만든다. USD 두 개는 scene_graph.usda 를 하위 층으로 불러온다)
  overlay.png     지도 위에 모델을 겹쳐 그린 그림. 먼저 이것을 본다
  report.json     모델이 지도, 라이다 기록과 얼마나 맞는지

방법
  1. 빈 곳(복도, 방)의 사각형들을 1 cm 격자에 그리고, 그 둘레를 벽 두께만큼 부풀려 벽을 만든다. 문은 벽에 구멍을 낸다.
     이렇게 하면 벽이 끊긴 데 없이 닫히고, 복도와 방 사이 벽처럼 양쪽에서 본 벽은 저절로 하나로 붙는다.
  2. 문짝, 둥근 물체처럼 따로 적은 것을 얹는다.
  3. 지도의 막힌 칸 가운데 위의 구조로 설명되지 않는 것(가구 등)은 낮은 상자("scanned")로 넣는다. 주행 중에 서 있던 사람처럼
     다시 그 자리를 봤을 때 없던 것은 뺀다 (그 칸을 맞힌 라이다 광선과 그 칸을 지나간 광선의 비율로 가린다).
  4. 모델을 지도와 비교하고, 실제 주행 자세에서 모델에 가상의 라이다를 쏘아 실제 라이다 값과 비교한다.

좌표: USD 의 세계 좌표는 지도 좌표와 같다 (단위 m, Z 가 위). 건물 축에 맞춘 부분은 /Site/Structure 아래에 두고 그 전체를
frame.yaw_deg 만큼 돌려 놓았다. 그래서 실제 로봇의 지도 위 자세를 그대로 이 환경에 쓸 수 있다.
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = 0.01                 # m, 모델을 그리는 격자
LIDAR_X = -0.032           # m, 라이다는 로봇 중심보다 3.2 cm 뒤
# 종류별 색 (r, g, b)
COLORS = {
    "wall": (0.60, 0.60, 0.58), "wall_assumed": (0.25, 0.42, 0.72), "lintel": (0.60, 0.60, 0.58),
    "floor_corridor": (0.22, 0.24, 0.27), "floor_room": (0.33, 0.27, 0.19), "floor_unknown": (0.16, 0.17, 0.19),
    "base": (0.03, 0.03, 0.04), "leaf": (0.40, 0.22, 0.08), "panel": (0.40, 0.22, 0.08),
    "object": (0.06, 0.42, 0.26), "scanned": (0.85, 0.48, 0.05),
}       # 렌더링하면 이보다 밝게 나온다 (햇빛 세기 때문). 바닥을 어둡게 해야 벽과 구별된다
KIND_KO = {"wall": "벽", "wall_assumed": "벽(가정)", "lintel": "문 위 벽", "leaf": "문짝", "panel": "닫힌 문", "object": "물체",
           "scanned": "지도에서 온 것"}


def to_world(s, t, phi):
    c, n = math.cos(phi), math.sin(phi)
    return s * c - t * n, s * n + t * c


def to_site(x, y, phi):
    c, n = math.cos(phi), math.sin(phi)
    return x * c + y * n, -x * n + y * c


class Raster:
    """건물 축 좌표의 1 cm 격자. 배열은 [t 방향 줄, s 방향 칸]."""

    def __init__(self, s0, t0, s1, t1):
        self.s0, self.t0 = s0, t0
        self.w, self.h = int(math.ceil((s1 - s0) / RES)), int(math.ceil((t1 - t0) / RES))

    def zeros(self):
        return np.zeros((self.h, self.w), np.uint8)

    def col(self, s):
        return int(round((s - self.s0) / RES))

    def row(self, t):
        return int(round((t - self.t0) / RES))

    def fill(self, m, rect, v=1):
        c0, c1 = sorted((self.col(rect[0]), self.col(rect[2])))
        r0, r1 = sorted((self.row(rect[1]), self.row(rect[3])))
        m[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = v

    def poly(self, m, pts, v=1):
        p = np.array([[(s - self.s0) / RES, (t - self.t0) / RES] for s, t in pts])
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], v)

    def rect(self, c0, r0, c1, r1):
        return [self.s0 + c0 * RES, self.t0 + r0 * RES, self.s0 + c1 * RES, self.t0 + r1 * RES]

    def index(self, s, t):
        ci = np.floor((np.asarray(s) - self.s0) / RES).astype(np.int64)
        ri = np.floor((np.asarray(t) - self.t0) / RES).astype(np.int64)
        return ri, ci, (ci >= 0) & (ci < self.w) & (ri >= 0) & (ri < self.h)


def square(m_):
    k = max(1, int(round(m_ / RES)))
    return np.ones((2 * k + 1, 2 * k + 1), np.uint8)


def mask_rects(mask):
    """참인 칸들을 겹치지 않는 직사각형으로 나눈다. (c0, r0, c1, r1), 끝은 포함하지 않는다."""
    h = mask.shape[0]
    out, open_ = [], {}
    for r in range(h + 1):
        runs = set()
        if r < h:
            d = np.diff(np.r_[0, mask[r].astype(np.int8), 0])
            runs = set(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))
        for key in list(open_):
            if key not in runs:
                out.append((key[0], open_.pop(key), key[1], r))
        for key in runs:
            if key not in open_:
                open_[key] = r
    return out


def leaf_box(hinge, length, heading_deg, thick):
    """문짝: 경첩에서 heading 쪽으로 length 만큼 뻗은 얇은 상자. (중심, 크기, 방향)"""
    a = math.radians(heading_deg)
    return [hinge[0] + length / 2 * math.cos(a), hinge[1] + length / 2 * math.sin(a)], [length, thick], heading_deg


def corners(c, size, yaw_deg):
    a = math.radians(yaw_deg)
    ca, sa = math.cos(a), math.sin(a)
    hx, hy = size[0] / 2, size[1] / 2
    return [[c[0] + ca * dx - sa * dy, c[1] + sa * dx + ca * dy] for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def load_map(map_dir):
    y = (map_dir / "map.yaml").read_text()
    res = float(re.search(r"resolution:\s*([-\d.eE]+)", y).group(1))
    o = re.search(r"origin:\s*\[\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)", y)
    pgm = cv2.imread(str(map_dir / "map.pgm"), cv2.IMREAD_UNCHANGED)
    return np.flipud(pgm), res, (float(o.group(1)), float(o.group(2)))        # 0 번 줄이 y 가 가장 작은 쪽


def find_scans(map_name):
    for w in sorted((ROOT / "mapping" / "work").glob(f"{map_name}_*"), reverse=True):
        if (w / "scans.npz").exists():
            return w / "scans.npz"
    return None


def transient(cells, t, rng, lx, ly, yaw, bin_s=30.0):
    """칸마다, 주행 중 한때만 있던 것(서 있던 사람 등)인지 가린다.

    그 칸을 겨눈 광선을 30초 구간별로 나눠, 칸에서 멈춘 것(맞힘)과 칸을 지나 더 멀리 간 것(지나감)을 센다.
    어느 구간에서는 또렷이 있었는데(맞힘이 절반 이상) 1분 넘게 떨어진 다른 구간에서는 또렷이 없었으면(거의 다 지나감) 한때만 있던 것이다.
    가는 다리의 가구처럼 볼 때마다 조금씩만 맞는 것, 한 번만 지나가며 본 것은 여기에 걸리지 않는다."""
    n = rng.shape[1]
    nb = int((t[-1] - t[0]) // bin_s) + 1
    tb = ((t - t[0]) // bin_s).astype(np.int64)
    out = np.zeros(len(cells), bool)
    for j, (cx, cy) in enumerate(cells):
        dx, dy = cx - lx, cy - ly
        d = np.hypot(dx, dy)
        rows = np.where((d > 0.3) & (d < 4.5))[0]
        if not len(rows):
            continue
        dd = d[rows]
        i0 = np.round(np.degrees(np.arctan2(dy[rows], dx[rows]) - yaw[rows]) * n / 360.0).astype(np.int64) % n
        hits, passes = np.zeros(nb), np.zeros(nb)
        for off in (-1, 0, 1):
            r = rng[rows, (i0 + off) % n]
            v = (r > 0) & ((dd <= 2.5) if off else True)        # 먼 칸은 가운데 광선만 쓴다 (옆 광선은 칸을 벗어난다)
            hits += np.bincount(tb[rows], weights=v & (np.abs(r - dd) <= 0.12), minlength=nb)
            passes += np.bincount(tb[rows], weights=v & (r > dd + 0.20), minlength=nb)
        there = np.where((hits >= 8) & (hits >= passes))[0]
        gone = np.where((passes >= 12) & (hits <= 0.05 * passes))[0]
        out[j] = any(all(abs(g - p) >= 3 for p in there) for g in gone) if len(there) else False
    return out


def cast(R, solid, phi, rng, lx, ly, yaw, step, rmax=6.0):
    """실제 주행 자세에서 모델에 가상의 라이다를 쏜다. (가상 거리, 실제 거리) 를 광선별로 모아 준다."""
    n = rng.shape[1]
    ang = np.radians(np.arange(n) * 360.0 / n)
    dist = np.arange(0.06, rmax, RES)
    sim_all, real_all = [], []
    for k in range(0, len(lx), step):
        ls, lt = to_site(lx[k], ly[k], phi)
        a = ang + yaw[k] - phi
        ri, ci, ok = R.index(ls + np.outer(np.cos(a), dist), lt + np.outer(np.sin(a), dist))
        hit = np.zeros(ci.shape, bool)
        hit[ok] = solid[ri[ok], ci[ok]] > 0
        sim_all.append(np.where(hit.any(axis=1), dist[hit.argmax(axis=1)], np.inf))
        real_all.append(rng[k])
    return np.concatenate(sim_all), np.concatenate(real_all)


def compare(sim, real, rmax=5.5):
    m = (real > 0.15) & (real < rmax)
    d = sim[m] - real[m]
    fin = np.isfinite(d)
    a = np.abs(d[fin])
    return {"rays": int(m.sum()), "median_abs_cm": round(float(np.median(a)) * 100, 1), "p90_abs_cm": round(float(np.percentile(a, 90)) * 100, 1),
            "bias_cm": round(float(np.median(d[fin])) * 100, 1),
            "within_5cm": round(float(np.mean(np.abs(d) <= 0.05)), 3), "within_10cm": round(float(np.mean(np.abs(d) <= 0.10)), 3),
            "within_20cm": round(float(np.mean(np.abs(d) <= 0.20)), 3),
            "model_too_far": round(float(np.mean(d > 0.20)), 3), "model_too_near": round(float(np.mean(d < -0.20)), 3)}


def build(site_dir):
    site = json.loads((site_dir / "site.json").read_text(encoding="utf-8"))
    phi = math.radians(site["frame"]["yaw_deg"])
    T, H = site["wall"]["thickness_m"], site["wall"]["height_m"]
    cut = site["wall"].get("cut_height_m", 0.6)
    door_h, leaf_t = site["door"]["height_m"], site["door"]["leaf_thickness_m"]
    map_dir = ROOT / site["map"]
    notes = []

    # ── 1. 빈 곳과 벽 ──
    rects = [r for sp in site["spaces"] for r in sp["rects"]] + [d["rect"] for d in site["doors"]]
    lo = [min(min(r[0], r[2]) for r in rects), min(min(r[1], r[3]) for r in rects)]
    hi = [max(max(r[0], r[2]) for r in rects), max(max(r[1], r[3]) for r in rects)]
    pad = T + 0.6
    R = Raster(lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad)
    solid_in = R.zeros()
    for so in site.get("solids", []):
        R.fill(solid_in, so["rect"])
    spaces = {}
    for sp in site["spaces"]:
        m = R.zeros()
        for r in sp["rects"]:
            R.fill(m, r)
        spaces[sp["id"]] = (m > 0) & (solid_in == 0)
    door_m = R.zeros()
    for d in site["doors"]:
        R.fill(door_m, d["rect"])
    free = np.zeros((R.h, R.w), bool)
    for m in spaces.values():
        free |= m
    free |= door_m > 0
    wall = (cv2.dilate(free.astype(np.uint8), square(T)) > 0) & ~free
    wall |= (solid_in > 0) & ~free
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~(free | wall)).astype(np.uint8), connectivity=4)
    for i in range(1, n):                                  # 벽으로 둘러싸인 작은 빈틈은 메운다
        x, y, w, h, area = stats[i]
        if x > 0 and y > 0 and x + w < R.w and y + h < R.h and area * RES * RES < 1.5:
            wall[lab == i] = True
    band = R.zeros()                                       # 가정으로 둔 벽이 놓이는 띠
    for sp in site["spaces"]:
        s0, t0 = min(r[0] for r in sp["rects"]), min(r[1] for r in sp["rects"])
        s1, t1 = max(r[2] for r in sp["rects"]), max(r[3] for r in sp["rects"])
        for side in sp.get("assumed", {}):
            for r in sp["rects"]:
                if side == "W" and r[0] == s0:
                    R.fill(band, [r[0] - T, r[1], r[0], r[3]])
                elif side == "E" and r[2] == s1:
                    R.fill(band, [r[2], r[1], r[2] + T, r[3]])
                elif side == "S" and r[1] == t0:
                    R.fill(band, [r[0], r[1] - T, r[2], r[1]])
                elif side == "N" and r[3] == t1:
                    R.fill(band, [r[0], r[3], r[2], r[3] + T])
    prims = []

    def add_site_box(kind, pid, rect, z, extra=None):
        prims.append(dict({"kind": kind, "id": pid, "frame": "site", "shape": "box", "c": [(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2],
                           "size": [abs(rect[2] - rect[0]), abs(rect[3] - rect[1])], "yaw_deg": 0.0, "z": list(z)}, **(extra or {})))

    for kind, m in (("wall", wall & (band == 0)), ("wall_assumed", wall & (band > 0))):
        for i, (c0, r0, c1, r1) in enumerate(mask_rects(m)):
            add_site_box(kind, f"{'w' if kind == 'wall' else 'wa'}_{i + 1:04d}", R.rect(c0, r0, c1, r1), (0.0, H))
    floor_kind = {"corridor": "floor_corridor", "room": "floor_room"}
    for sp in site["spaces"]:
        for i, (c0, r0, c1, r1) in enumerate(mask_rects(spaces[sp["id"]])):
            add_site_box(floor_kind.get(sp["kind"], "floor_unknown"), f"f_{sp['id']}_{i + 1}", R.rect(c0, r0, c1, r1), (-0.05, 0.0), {"space": sp["id"]})
    for d in site["doors"]:
        add_site_box("floor_corridor", f"f_{d['id']}", d["rect"], (-0.05, 0.0), {"door": d["id"]})
        if H > door_h:
            add_site_box("lintel", f"lintel_{d['id']}", d["rect"], (door_h, H), {"door": d["id"]})
    add_site_box("base", "base", [R.s0, R.t0, R.s0 + R.w * RES, R.t0 + R.h * RES], (-0.10, -0.05))

    # ── 2. 문짝, 닫힌 문, 물체 ──
    extra_m = R.zeros()
    for d in site["doors"]:
        if d.get("leaf"):
            c, size, yaw = leaf_box(d["leaf"]["hinge"], d["leaf"]["length_m"], d["leaf"]["heading_deg"], leaf_t)
            prims.append({"kind": "leaf", "id": f"leaf_{d['id']}", "frame": "site", "shape": "box", "c": c, "size": size, "yaw_deg": yaw,
                          "z": [0.0, door_h], "door": d["id"]})
            R.poly(extra_m, corners(c, size, yaw))
    for lf in site.get("leaves", []):
        a, b = lf["from"], lf["to"]
        c, size, yaw = leaf_box(a, math.hypot(b[0] - a[0], b[1] - a[1]), math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), leaf_t)
        prims.append({"kind": "leaf", "id": lf["id"], "frame": "site", "shape": "box", "c": c, "size": size, "yaw_deg": yaw, "z": [0.0, door_h]})
        R.poly(extra_m, corners(c, size, yaw))
    for p in site.get("panels", []):
        add_site_box("panel", p["id"], p["rect"], (0.0, door_h))
        R.fill(extra_m, p["rect"])
    for o in site.get("objects", []):
        prims.append({"kind": "object", "id": o["id"], "frame": "site", "shape": "cylinder", "c": list(o["center"]), "r": o["radius_m"],
                      "z": [0.0, o["height_m"]]})
        cv2.circle(extra_m, (int(round((o["center"][0] - R.s0) / RES)), int(round((o["center"][1] - R.t0) / RES))), int(round(o["radius_m"] / RES)), 1, -1)
    structure = wall | (extra_m > 0)

    # ── 3. 지도에서 온 것 ──
    grid, mres, origin = load_map(map_dir)
    occ = grid == 0
    rr, cc = np.where(occ)
    ox, oy = origin[0] + (cc + 0.5) * mres, origin[1] + (rr + 0.5) * mres
    ri, ci, inside = R.index(*to_site(ox, oy, phi))
    sc_opt = site.get("scanned", {})
    near = cv2.dilate(structure.astype(np.uint8), square(sc_opt.get("explained_within_m", 0.10))) > 0
    in_free = cv2.dilate(free.astype(np.uint8), square(0.05)) > 0
    explained = np.zeros(len(rr), bool)
    cand = np.zeros(len(rr), bool)
    explained[inside] = near[ri[inside], ci[inside]]
    cand[inside] = in_free[ri[inside], ci[inside]]
    cand &= ~explained
    scans_file = find_scans(map_dir.name)
    path = np.loadtxt(map_dir / "path.csv", delimiter=",", skiprows=1)
    gone = np.zeros(len(rr), bool)
    lidar = None
    if scans_file is not None:
        sc = np.load(scans_file)
        if len(sc["t"]) == len(path):
            yaw = path[:, 3]
            lidar = (sc["r"], path[:, 1] + LIDAR_X * np.cos(yaw), path[:, 2] + LIDAR_X * np.sin(yaw), yaw)
            sel = np.arange(0, len(path), 2)
            gone[cand] = transient(np.c_[ox[cand], oy[cand]], sc["t"][sel], lidar[0][sel], lidar[1][sel], lidar[2][sel], yaw[sel])
        else:
            notes.append("라이다 기록과 경로의 개수가 달라 쓰지 못했다")
    else:
        notes.append("라이다 기록(scans.npz)을 찾지 못해 사람 걸러 내기와 라이다 비교를 건너뛰었다")
    keep = cand & ~gone
    km = np.zeros(grid.shape, np.uint8)
    km[rr[keep], cc[keep]] = 1
    n, lab, stats, _ = cv2.connectedComponentsWithStats(km, connectivity=8)
    small = 0
    scan_m = R.zeros()
    k_id = 0
    for i in range(1, n):
        if stats[i][4] < sc_opt.get("min_cells", 4):
            small += int(stats[i][4])
            continue
        for c0, r0, c1, r1 in mask_rects(lab == i):
            k_id += 1
            x0, y0, x1, y1 = origin[0] + c0 * mres, origin[1] + r0 * mres, origin[0] + c1 * mres, origin[1] + r1 * mres
            prims.append({"kind": "scanned", "id": f"s_{k_id:04d}", "frame": "world", "shape": "box", "c": [(x0 + x1) / 2, (y0 + y1) / 2],
                          "size": [x1 - x0, y1 - y0], "yaw_deg": 0.0, "z": [0.0, sc_opt.get("height_m", 0.5)]})
            R.poly(scan_m, [to_site(x, y, phi) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    cells = {"map_occupied": int(len(rr)), "explained_by_structure": int(explained.sum()), "kept_as_scanned": int(keep.sum()) - small,
             "dropped_as_transient": int((cand & ~keep).sum()), "dropped_as_small": small,
             "outside_model": int((~explained & ~cand).sum())}

    # ── 4. 지도, 라이다 기록과 비교 ──
    fr, fc = np.where(grid == 254)
    ri2, ci2, in2 = R.index(*to_site(origin[0] + (fc + 0.5) * mres, origin[1] + (fr + 0.5) * mres, phi))
    in_wall = np.zeros(len(fr), bool)
    in_wall[in2] = cv2.erode(structure.astype(np.uint8), square(0.03))[ri2[in2], ci2[in2]] > 0     # 벽 속으로 3 cm 넘게 들어간 빈 칸
    report = {"site": site["name"], "map": site["map"], "built": time.strftime("%Y-%m-%d %H:%M:%S"),
              "frame_yaw_deg": site["frame"]["yaw_deg"], "cells": cells,
              "map_vs_model": {"occupied_cells_explained": round((cells["explained_by_structure"] + cells["kept_as_scanned"]) /
                                                                 max(1, cells["map_occupied"] - cells["outside_model"] - cells["dropped_as_transient"]), 3),
                               "free_cells_inside_model_walls": round(float(in_wall.mean()), 4)},
              "counts": {}, "notes": notes}
    if lidar is not None:
        for name, solid in (("structure_only", structure), ("with_scanned", structure | (scan_m > 0))):
            sim, real = cast(R, solid, phi, lidar[0], lidar[1], lidar[2], lidar[3], step=4)
            report.setdefault("lidar_vs_model", {})[name] = compare(sim, real)
    for p in prims:
        report["counts"][p["kind"]] = report["counts"].get(p["kind"], 0) + 1

    # ── 5. 내보내기 ──
    tags = json.loads((map_dir / "tags.json").read_text(encoding="utf-8")) if (map_dir / "tags.json").exists() else []
    places = [{"id": t["id"], "name": t.get("name", ""), "kind": t["kind"], "x": t["x"], "y": t["y"], "yaw": t["yaw"], "width_m": t.get("width_m")}
              for t in tags]
    route = make_route(path, tags)
    model = to_model(site, prims, phi, places, route, R)
    (site_dir / "model.json").write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    import scene_graph                                      # 같은 폴더의 scene_graph.py: 3D scene graph 를 만들고 USD 의 한 층으로도 적는다

    graph = scene_graph.build(site_dir, site, model)
    report["scene_graph"] = {"nodes": graph["counts"], "edges": {t: sum(1 for e in graph["edges"] if e["type"] == t)
                                                                 for t in sorted({e["type"] for e in graph["edges"]})}}
    (site_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_usd(site_dir / "site.usda", site, prims, places, phi, None)
    write_usd(site_dir / "site_cut.usda", site, prims, places, phi, cut)
    draw_overlay(site_dir / "overlay.png", grid, mres, origin, model, map_dir)
    return report, model


def make_route(path, tags):
    """실제 주행 경로를 0.4 m 간격의 지점으로 줄인다: 첫 지점 표시에서 가장 먼 지점 표시까지 (가는 길)."""
    places = [t for t in tags if t["kind"] == "place"]
    if len(places) >= 2:
        a = places[0]
        b = max(places[1:], key=lambda t: math.hypot(t["x"] - a["x"], t["y"] - a["y"]))
        i1 = int(np.argmin(np.hypot(path[:, 1] - b["x"], path[:, 2] - b["y"])))       # 가장 먼 지점에 닿은 때
        i0 = int(np.argmin(np.hypot(path[: i1 + 1, 1] - a["x"], path[: i1 + 1, 2] - a["y"])))    # 그 전에 출발 지점에 가장 가까웠던 때
        seg = path[i0: i1 + 1]                                    # (왕복하면 끝에도 출발 지점을 지나므로 앞쪽에서만 찾는다)
    else:
        seg = path
    pts = [[float(seg[0, 1]), float(seg[0, 2])]]
    for x, y in seg[:, 1:3]:
        if math.hypot(x - pts[-1][0], y - pts[-1][1]) >= 0.4:
            pts.append([float(x), float(y)])
    if math.hypot(seg[-1, 1] - pts[-1][0], seg[-1, 2] - pts[-1][1]) > 0.1:
        pts.append([float(seg[-1, 1]), float(seg[-1, 2])])
    return [[round(x, 3), round(y, 3)] for x, y in pts]


def to_model(site, prims, phi, places, route, R):
    """세계(지도) 좌표로 옮긴 상자 목록."""
    out = []
    for p in prims:
        q = {k: p[k] for k in ("kind", "id", "shape") if k in p}
        q["z"] = [round(p["z"][0], 3), round(p["z"][1], 3)]
        if p["frame"] == "site":
            cx, cy = to_world(p["c"][0], p["c"][1], phi)
            yaw = p.get("yaw_deg", 0.0) + math.degrees(phi)
        else:
            (cx, cy), yaw = p["c"], p.get("yaw_deg", 0.0)
        q["c"] = [round(cx, 4), round(cy, 4)]
        if p["shape"] == "box":
            q["size"] = [round(p["size"][0], 4), round(p["size"][1], 4)]
            q["yaw_deg"] = round(yaw, 3)
            q["poly"] = [[round(x, 3), round(y, 3)] for x, y in corners((cx, cy), p["size"], yaw)]
        else:
            q["r"] = p["r"]
        out.append(q)
    xs = [x for q in out if q["kind"] != "base" for x in ([c[0] for c in q["poly"]] if "poly" in q else [q["c"][0] - q["r"], q["c"][0] + q["r"]])]
    ys = [y for q in out if q["kind"] != "base" for y in ([c[1] for c in q["poly"]] if "poly" in q else [q["c"][1] - q["r"], q["c"][1] + q["r"]])]
    labels = []
    for sp in site["spaces"]:
        r = max(sp["rects"], key=lambda r: abs((r[2] - r[0]) * (r[3] - r[1])))
        at = sp.get("label_at") or [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2]      # 이름을 적을 자리. 안 주면 가장 큰 사각형의 가운데
        x, y = to_world(at[0], at[1], phi)
        labels.append({"id": sp["id"], "kind": sp["kind"], "name": sp["name"], "x": round(x, 3), "y": round(y, 3)})
    return {"name": site["name"], "title": site.get("title", site["name"]), "map": site["map"], "frame_yaw_deg": site["frame"]["yaw_deg"],
            "view_rotate_deg": site.get("view", {}).get("rotate_deg", 0), "wall_height_m": site["wall"]["height_m"],
            "cut_height_m": site["wall"].get("cut_height_m", 0.6),
            "bounds": [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)],
            "prims": out, "places": places, "spaces": labels, "route": route}


def write_usd(path, site, prims, places, phi, cut):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Site")
    stage.SetDefaultPrim(root.GetPrim())
    rp = root.GetPrim()
    for k, v in (("name", site["name"]), ("title", site.get("title", "")), ("source_map", site["map"]),
                 ("variant", "full" if cut is None else f"cut {cut:g} m")):
        rp.CreateAttribute(f"labrunner:{k}", Sdf.ValueTypeNames.String).Set(v)
    rp.CreateAttribute("labrunner:frame_yaw_deg", Sdf.ValueTypeNames.Double).Set(site["frame"]["yaw_deg"])
    rp.SetMetadata("comment", "LabRunner twin environment generated by twin/build_site.py from the robot's own lidar map. "
                              "World coordinates equal the map frame (metres, Z up).")
    mats = {}
    UsdGeom.Scope.Define(stage, "/Site/Looks")
    for kind, col in COLORS.items():
        m = UsdShade.Material.Define(stage, f"/Site/Looks/{kind}")
        sh = UsdShade.Shader.Define(stage, f"/Site/Looks/{kind}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mats[kind] = m
    struct = UsdGeom.Xform.Define(stage, "/Site/Structure")
    UsdGeom.XformCommonAPI(struct).SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(phi)))
    UsdGeom.Xform.Define(stage, "/Site/Scanned")
    groups = {"wall": "Walls", "wall_assumed": "WallsAssumed", "lintel": "Walls", "floor_corridor": "Floors", "floor_room": "Floors",
              "floor_unknown": "Floors", "base": "Floors", "leaf": "Doors", "panel": "Doors", "object": "Objects"}
    made = set()
    for p in prims:
        z0, z1 = p["z"]
        if cut is not None and p["kind"] not in ("base", "floor_corridor", "floor_room", "floor_unknown"):
            if z0 >= cut:
                continue                                  # 문 위 벽은 자른 높이보다 위에 있다
            z1 = min(z1, cut)
        parent = "/Site/Scanned" if p["frame"] == "world" else f"/Site/Structure/{groups[p['kind']]}"
        if parent not in made and p["frame"] != "world":
            UsdGeom.Xform.Define(stage, parent)
            made.add(parent)
        prim_path = f"{parent}/{p['id']}"
        if p["shape"] == "box":
            g = UsdGeom.Cube.Define(stage, prim_path)
            g.CreateSizeAttr(1.0)
            g.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
            api = UsdGeom.XformCommonAPI(g)
            api.SetTranslate(Gf.Vec3d(p["c"][0], p["c"][1], (z0 + z1) / 2))
            if p.get("yaw_deg"):
                api.SetRotate(Gf.Vec3f(0.0, 0.0, p["yaw_deg"]))
            api.SetScale(Gf.Vec3f(p["size"][0], p["size"][1], z1 - z0))
        else:
            g = UsdGeom.Cylinder.Define(stage, prim_path)
            g.CreateAxisAttr("Z")
            g.CreateRadiusAttr(p["r"])
            g.CreateHeightAttr(z1 - z0)
            g.CreateExtentAttr([(-p["r"], -p["r"], -(z1 - z0) / 2), (p["r"], p["r"], (z1 - z0) / 2)])
            UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(p["c"][0], p["c"][1], (z0 + z1) / 2))
        g.CreateDisplayColorAttr([Gf.Vec3f(*COLORS[p["kind"]])])
        prim = g.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[p["kind"]])
        prim.CreateAttribute("labrunner:kind", Sdf.ValueTypeNames.String).Set(p["kind"])
        for key in ("space", "door"):
            if key in p:
                prim.CreateAttribute(f"labrunner:{key}", Sdf.ValueTypeNames.String).Set(p[key])
    UsdGeom.Xform.Define(stage, "/Site/Places")
    for t in places:
        x = UsdGeom.Xform.Define(stage, f"/Site/Places/{t['id']}")
        api = UsdGeom.XformCommonAPI(x)
        api.SetTranslate(Gf.Vec3d(t["x"], t["y"], 0.0))
        api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(t["yaw"])))
        x.GetPrim().CreateAttribute("labrunner:kind", Sdf.ValueTypeNames.String).Set(t["kind"])
        x.GetPrim().CreateAttribute("labrunner:name", Sdf.ValueTypeNames.String).Set(t.get("name") or t["id"])
        if t.get("width_m"):
            x.GetPrim().CreateAttribute("labrunner:width_m", Sdf.ValueTypeNames.Double).Set(float(t["width_m"]))
    if (Path(path).parent / "scene_graph.usda").exists():   # 의미 층: 3D scene graph (/Site/SceneGraph). twin/scene_graph.py 가 만든다
        stage.GetRootLayer().subLayerPaths.append("./scene_graph.usda")
    stage.GetRootLayer().Export(str(path))


def draw_overlay(out, grid, mres, origin, model, map_dir):
    """지도(회색) 위에 모델을 반투명하게 겹쳐 그린다. 방향은 지도 그림(preview.png)과 같게 한다."""
    rot = 0
    lab = map_dir / "labels.json"
    if lab.exists():
        try:
            rot = int(json.loads(lab.read_text(encoding="utf-8")).get("rotate_deg", 0)) % 360
        except (ValueError, TypeError):
            rot = 0
    b = model["bounds"]                                    # 모델이 지도보다 넓으면(가정으로 둔 방 벽) 그만큼 바탕을 넓힌다
    left = max(0, int(math.ceil((origin[0] - b[0]) / mres)) + 4)
    low = max(0, int(math.ceil((origin[1] - b[1]) / mres)) + 4)
    right = max(0, int(math.ceil((b[2] - origin[0]) / mres)) + 4 - grid.shape[1])
    high = max(0, int(math.ceil((b[3] - origin[1]) / mres)) + 4 - grid.shape[0])
    grid = np.pad(grid, ((low, high), (left, right)), constant_values=205)
    origin = (origin[0] - left * mres, origin[1] - low * mres)
    h, w = grid.shape
    s = int(max(3, min(6, 2400 // max(h, w))))
    img = np.full((h, w, 3), 215, np.uint8)
    img[grid == 254] = 255
    img[grid == 0] = 70
    img = cv2.resize(np.flipud(img), (w * s, h * s), interpolation=cv2.INTER_NEAREST)
    k, bw, bh = (rot // 90) % 4, w * s, h * s
    img = np.ascontiguousarray(np.rot90(img, k))

    def px(x, y):
        u, v = (x - origin[0]) / mres * s, (h - (y - origin[1]) / mres) * s
        if k == 1:
            u, v = v, bw - u
        elif k == 2:
            u, v = bw - u, bh - v
        elif k == 3:
            u, v = bh - v, u
        return int(round(u)), int(round(v))

    col = {"wall": (200, 90, 0), "wall_assumed": (230, 180, 110), "leaf": (0, 100, 230), "panel": (0, 100, 230), "object": (0, 150, 0),
           "scanned": (190, 0, 190)}
    layer = img.copy()
    for p in model["prims"]:
        if p["kind"] not in col:
            continue
        if p["shape"] == "box":
            cv2.fillPoly(layer, [np.array([px(x, y) for x, y in p["poly"]], np.int32)], col[p["kind"]])
        else:
            cv2.circle(layer, px(*p["c"]), int(round(p["r"] / mres * s)), col[p["kind"]], -1)
    img = cv2.addWeighted(layer, 0.55, img, 0.45, 0)
    for p in model["prims"]:
        if p["kind"] in ("wall", "wall_assumed") and p["shape"] == "box":
            cv2.polylines(img, [np.array([px(x, y) for x, y in p["poly"]], np.int32)], True, col[p["kind"]], 1, cv2.LINE_AA)
    for sp in model["spaces"]:
        if sp["name"].isascii():
            cv2.putText(img, sp["name"], px(sp["x"], sp["y"]), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 40), 2, cv2.LINE_AA)
    pts = np.array([px(x, y) for x, y in model["route"]], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (40, 40, 200), 2, cv2.LINE_AA)
    for t in model["places"]:
        if t["kind"] == "place":
            cv2.circle(img, px(t["x"], t["y"]), 7, (40, 40, 200), -1, cv2.LINE_AA)
            cv2.putText(img, t["id"], (px(t["x"], t["y"])[0] + 10, px(t["x"], t["y"])[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 200), 2, cv2.LINE_AA)
    pad = 40
    img = cv2.copyMakeBorder(img, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    y0 = img.shape[0] - 14
    x = 12
    for name, c in (("wall", col["wall"]), ("assumed wall", col["wall_assumed"]), ("door leaf", col["leaf"]), ("object", col["object"]),
                    ("from the map (furniture)", col["scanned"]), ("real route", (40, 40, 200)), ("map: dark grey", (70, 70, 70))):
        cv2.rectangle(img, (x, y0 - 12), (x + 16, y0 + 2), c, -1)
        cv2.putText(img, name, (x + 22, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        x += 40 + 9 * len(name)
    cv2.imwrite(str(out), img)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    site_dir = Path(sys.argv[1])
    if not site_dir.is_dir():
        site_dir = ROOT / "twin" / "sites" / sys.argv[1]
    if not (site_dir / "site.json").exists():
        sys.exit(f"site.json 이 없습니다: {site_dir}")
    report, model = build(site_dir)
    c, n = report["cells"], report["counts"]
    b = model["bounds"]
    print(f"환경: {model['title']}  ({b[2] - b[0]:.1f} x {b[3] - b[1]:.1f} m)")
    print("만든 것: " + ", ".join(f"{KIND_KO[k]} {n[k]}개" for k in KIND_KO if k in n) + f", 바닥 {sum(v for k, v in n.items() if k.startswith('floor'))}개")
    print(f"지도의 막힌 칸 {c['map_occupied']}개: 구조로 설명 {c['explained_by_structure']}, 가구 등으로 넣음 {c['kept_as_scanned']}, "
          f"사람으로 보고 뺌 {c['dropped_as_transient']}, 작아서 뺌 {c['dropped_as_small']}, 모델 밖 {c['outside_model']}")
    mv = report["map_vs_model"]
    print(f"지도와 비교: 모델 안의 막힌 칸 가운데 {mv['occupied_cells_explained'] * 100:.1f} % 가 모델에 있다. "
          f"지도의 빈 칸 가운데 {mv['free_cells_inside_model_walls'] * 100:.2f} % 가 모델의 벽 속에 있다")
    for name, ko in (("structure_only", "구조만"), ("with_scanned", "가구까지")):
        r = report.get("lidar_vs_model", {}).get(name)
        if r:
            print(f"라이다와 비교 ({ko}): 광선 {r['rays']}개, 차이 중앙값 {r['median_abs_cm']} cm, 10 cm 안 {r['within_10cm'] * 100:.1f} %, "
                  f"20 cm 안 {r['within_20cm'] * 100:.1f} %, 모델이 20 cm 넘게 멀다 {r['model_too_far'] * 100:.1f} %, 가깝다 {r['model_too_near'] * 100:.1f} %")
    sg = report.get("scene_graph")
    if sg:
        print("3D scene graph: 마디 " + ", ".join(f"{k} {v}" for k, v in sg["nodes"].items()) + " / 선 " + ", ".join(f"{k} {v}" for k, v in sg["edges"].items()))
    for note in report["notes"]:
        print(f"주의: {note}")
    print(f"결과: {site_dir}  (overlay.png 를 먼저 본다)")


if __name__ == "__main__":
    main()
