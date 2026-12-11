#!/usr/bin/env python3
"""시뮬레이션 실험에서 로봇이 '보는' 부분: 지도에 없는 물체를 라이다로 찾아 따라가고, 비켜 갈 자리를 재서 scene graph 에 넣는다.

    smap = StaticMap(model)                       지도에서 만든 환경(model.json)의 고정물까지의 거리
    clusters = find_clusters(smap, scan)          라이다 한 바퀴에서 지도에 없는 점들의 묶음
    tracker.update(t, clusters)                   묶음을 시간에 따라 이어 붙여 속도를 잰다
    block = blocking(track, path)                 그 물체가 갈 길을 막는가
    graph2, geo = add_event(graph, geo, ...)      scene graph 에 본 물체, 막힌 길, 임시 우회로를 넣는다

여기까지는 모두 계산으로 한다 (언어 모델을 쓰지 않는다). 언어 모델이 하는 일은 이렇게 고친 scene graph 를 읽고
상황을 판단해 남은 일을 다시 계획하는 것이다 (llm/planner.py 의 replan).
numpy 와 cv2 가 필요하다 (axct_project 의 python).
"""
import copy
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "twin"))
import scene_graph  # noqa: E402

SOLID = ("wall", "wall_assumed", "leaf", "panel", "object", "scanned")
RES = 0.02                 # 거리 지도의 칸 크기 (m)
LIDAR_X = -0.032           # 로봇 중심에서 라이다까지 (m)
ROBOT_R = 0.11             # 로봇 몸체의 반 폭 (0.089 m) 에 조금 더한 값
NOVEL = 0.15               # 고정물에서 이만큼 넘게 떨어진 점을 '지도에 없는 것'으로 본다 (m)
BLOCK_MARGIN = 0.20        # 갈 길에서 로봇 몸체 밖으로 이만큼 안에 물체가 있으면 막힌 것으로 본다 (m)
LOOK_AHEAD = 4.0           # 갈 길을 이만큼 앞까지 살핀다 (m)
MOVING = 0.10              # 이 속도보다 빠르면 움직이는 물체로 본다 (m/s)


class StaticMap:
    """환경의 고정물(벽, 문짝, 가구 상자)까지의 거리. 좌표는 지도 좌표(m)."""

    def __init__(self, model):
        b, pad = model["bounds"], 0.5
        self.x0, self.y0 = b[0] - pad, b[1] - pad
        self.w = int(math.ceil((b[2] - b[0] + 2 * pad) / RES))
        self.h = int(math.ceil((b[3] - b[1] + 2 * pad) / RES))
        occ = np.zeros((self.h, self.w), np.uint8)
        for p in model["prims"]:
            if p["kind"] not in SOLID:
                continue
            if "poly" in p:
                cv2.fillPoly(occ, [self._px(np.array(p["poly"]))], 255)
            elif "r" in p:
                c = self._px(np.array([p["c"]]))[0]
                cv2.circle(occ, (int(c[0]), int(c[1])), int(round(p["r"] / RES)), 255, -1)
        self.dist = cv2.distanceTransform(255 - occ, cv2.DIST_L2, 5) * RES
        self.phi = math.radians(model.get("frame_yaw_deg", 0.0))

    def _px(self, xy):
        return np.round((np.asarray(xy, float) - [self.x0, self.y0]) / RES).astype(np.int32)

    def clear(self, x, y):
        """그 점에서 가장 가까운 고정물까지의 거리 (m). 배열도 받는다."""
        j = np.clip(np.round((np.asarray(x, float) - self.x0) / RES).astype(int), 0, self.w - 1)
        i = np.clip(np.round((np.asarray(y, float) - self.y0) / RES).astype(int), 0, self.h - 1)
        return self.dist[i, j]


def scan_points(scan):
    """라이다 한 바퀴를 지도 좌표의 점으로. (x, y, 광선 번호)"""
    x, y, yaw = scan["pose"]
    r = np.asarray(scan["ranges"], float)
    idx = np.nonzero((r > 0.12) & (r < 11.5))[0]
    a = yaw + idx * (2 * math.pi / len(r))
    lx, ly = x + LIDAR_X * math.cos(yaw), y + LIDAR_X * math.sin(yaw)
    return lx + r[idx] * np.cos(a), ly + r[idx] * np.sin(a), idx


def find_clusters(smap, scan, min_points=3, gap=0.30):
    """지도에 없는 점들을 가까운 것끼리 묶는다. 묶음마다 {"n", "x", "y", "pts"} (x, y 는 점들의 가운데)."""
    px, py, idx = scan_points(scan)
    new = smap.clear(px, py) > NOVEL
    pts = np.stack([px[new], py[new]], axis=1)
    groups, cur = [], []
    for p in pts:                                   # 점은 광선 순서(각도 순서)대로 있다
        if cur and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > gap:
            groups.append(cur)
            cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    if len(groups) > 1 and math.hypot(groups[0][0][0] - groups[-1][-1][0], groups[0][0][1] - groups[-1][-1][1]) <= gap:
        groups[0] = groups.pop() + groups[0]        # 한 바퀴의 처음과 끝이 이어지는 묶음
    out = []
    for g in groups:
        if len(g) >= min_points:
            a = np.array(g)
            out.append({"n": len(g), "x": float(a[:, 0].mean()), "y": float(a[:, 1].mean()), "pts": a})
    return out


class Tracker:
    """묶음을 시간에 따라 이어 붙인다. 물체마다 지난 자리와 속도를 가진다."""

    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, t, clusters):
        free = dict(self.tracks)
        for c in sorted(clusters, key=lambda c: -c["n"]):
            best, bd = None, 0.6
            for tid, tr in free.items():
                d = math.hypot(c["x"] - tr["x"], c["y"] - tr["y"])
                if d < bd:
                    best, bd = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"id": best, "born": t, "hist": []}
            else:
                del free[best]
            tr = self.tracks[best]
            tr.update(x=c["x"], y=c["y"], pts=c["pts"], seen=t)
            tr["hist"].append((t, c["x"], c["y"]))
            tr["hist"] = [h for h in tr["hist"] if t - h[0] <= 3.0]
        for tid in [tid for tid, tr in self.tracks.items() if t - tr["seen"] > 1.0]:
            del self.tracks[tid]

    def confirmed(self, t):
        """네 번 넘게, 0.4초 넘게 이어서 본 물체들."""
        return [tr for tr in self.tracks.values() if len(tr["hist"]) >= 5 and t - tr["born"] >= 0.4 and t - tr["seen"] <= 0.35]


def velocity(track, window=1.0):
    """최근 자리들에 직선을 맞춰 잰 속도 (vx, vy). 자료가 모자라면 (0, 0)."""
    h = [p for p in track["hist"] if track["seen"] - p[0] <= window]
    if len(h) < 4 or h[-1][0] - h[0][0] < 0.3:
        return 0.0, 0.0
    a = np.array(h)
    tt = a[:, 0] - a[:, 0].mean()
    den = float((tt * tt).sum())
    return float((tt * (a[:, 1] - a[:, 1].mean())).sum() / den), float((tt * (a[:, 2] - a[:, 2].mean())).sum() / den)


def resample(poly, step=0.05):
    """꺾은선을 일정한 간격의 점으로. (점 배열, 처음부터의 거리 배열)"""
    pts, dist, acc = [np.array(poly[0], float)], [0.0], 0.0
    for a, b in zip(poly, poly[1:]):
        a, b = np.array(a, float), np.array(b, float)
        seg = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(seg / step)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
            dist.append(acc + seg * k / n)
        acc += seg
    return np.array(pts), np.array(dist)


def blocking(track, path_pts, path_dist, start, look=LOOK_AHEAD):
    """물체가 갈 길(start 부터 look 미터)을 막는가. 막으면 로봇에서 그 자리까지 길을 따라 잰 거리(m), 아니면 None."""
    sel = (path_dist >= start) & (path_dist <= start + look)
    if not sel.any():
        return None
    p, d = path_pts[sel], path_dist[sel]
    gap = np.sqrt(((p[:, None, :] - track["pts"][None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    hit = np.nonzero(gap < ROBOT_R + BLOCK_MARGIN)[0]
    return float(d[hit[0]] - start) if len(hit) else None


# ── 길을 막지 않는 물체 ('본 물체') ──
SIGHT_AGE = 2.0            # 이만큼 이어서 본, 서 있는 것을 '본 물체'로 적는다 (초)
SIGHT_STILL = 0.06         # 그동안 가운데 자리가 이만큼 안에서만 움직였어야 한다 (m). 천천히 걷는 사람의 다리를 거른다
SIGHT_FRONT = math.radians(100)    # 로봇의 앞쪽(좌우 이 각도 안)에서 처음 본 것만. 사람은 로봇의 뒤나 옆에 서라고 했다: 뒤따라오는 사람을 물체로 적지 않는다
SIGHT_MIN = 0.20           # 보인 크기가 이보다 작으면 적지 않는다 (m). 가는 다리 하나, 잡음
SIGHT_RANGE = 4.0          # 로봇에서 이 안의 것만 (멀면 점이 성기고 자리가 부정확하다)
SIGHT_LANE = 1.25          # 복도의 길에서 이 안에 있는 것만. 방 안은 지도에 문 근처만 들어 있어 지도에 없는 가구가 많다: 그런 것은 적지 않는다


def seg_dist(p, a, b):
    """점 p 에서 선분 a-b 까지의 거리."""
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    k = 0.0 if den == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / den))
    return math.hypot(p[0] - (ax + k * dx), p[1] - (ay + k * dy))


def sightings(tracks, t, pose, lanes, things, path=None):
    """길을 막지는 않지만 지도에 없는, 서 있는 물체들: [{"xy", "size", "n"}] (size 는 지도의 x, y 방향 크기).
    tracks 는 Tracker.confirmed 가 준 것, pose 는 로봇의 자세 (x, y, yaw), lanes 는 복도의 길(꺾은선들), things 는 트윈에 이미 있는 (길을 막는) 물체들.
    path = (pts, dist, prog) 를 주면 지금 갈 길을 막는 것은 뺀다: 그것은 길 고치기가 다룬다."""
    out = []
    for tr in tracks:
        if t - tr["born"] < SIGHT_AGE or len(tr["pts"]) < 5:
            continue
        if math.hypot(*velocity(tr)) > MOVING or math.hypot(tr["x"] - pose[0], tr["y"] - pose[1]) > SIGHT_RANGE:
            continue
        h = np.array([q[1:] for q in tr["hist"] if t - q[0] <= SIGHT_AGE])
        if len(h) < 10 or float(np.ptp(h, axis=0).max()) > SIGHT_STILL:
            continue
        if abs((math.atan2(tr["y"] - pose[1], tr["x"] - pose[0]) - pose[2] + math.pi) % (2 * math.pi) - math.pi) > SIGHT_FRONT:
            continue
        lo, hi = tr["pts"].min(axis=0), tr["pts"].max(axis=0)
        if float((hi - lo).max()) < SIGHT_MIN:
            continue
        xy = [float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2]
        if min(seg_dist(xy, a, b) for ln in lanes for a, b in zip(ln, ln[1:])) > SIGHT_LANE:
            continue
        if any(math.hypot(xy[0] - o["xy"][0], xy[1] - o["xy"][1]) < 0.6 + max(o["width"], o["depth"]) / 2 for o in things):
            continue
        if path is not None and blocking(tr, *path) is not None:
            continue
        out.append({"xy": [round(xy[0], 3), round(xy[1], 3)], "size": [round(max(0.05, float(hi[0] - lo[0])), 2), round(max(0.05, float(hi[1] - lo[1])), 2)], "n": int(len(tr["pts"]))})
    return out


# ── 비켜 갈 자리 ──
def side_name(phi, nx, ny):
    """길의 옆 방향(nx, ny)을 건물 방위로 부른다. 이 환경에서 +s 는 동쪽, +t 는 북쪽이다."""
    s, t = scene_graph.to_site(nx, ny, phi)
    if abs(s) >= abs(t):
        return ("east", "동쪽") if s > 0 else ("west", "서쪽")
    return ("north", "북쪽") if t > 0 else ("south", "남쪽")


def bypass_options(smap, u_xy, v_xy, robot_xy, track, moving):
    """길 U→V 위의 물체를 양옆으로 비켜 가는 자리를 잰다.

    길을 따라가는 좌표(u: U 에서부터의 거리, l: 왼쪽으로의 거리)에서 물체의 범위를 구하고, 양쪽 옆에서 고정물과 물체 모두에서
    가장 멀리 떨어진 줄을 찾는다. 돌려주는 것: (길 좌표 정보, [옆마다 {"side", "ko", "width", "a", "b"}])
    a 는 우회 줄의 U 쪽 끝, b 는 V 쪽 끝 (지도 좌표). width 는 그 줄에서 쓸 수 있는 가장 좁은 폭 (m).
    """
    U, V = np.array(u_xy, float), np.array(v_xy, float)
    L = float(np.linalg.norm(V - U))
    e = (V - U) / L
    n = np.array([-e[1], e[0]])
    rel = track["pts"] - U
    pu, pl = rel @ e, rel @ n
    u0, u1, l0, l1 = float(pu.min()), float(pu.max()), float(pl.min()), float(pl.max())
    ur = float((np.array(robot_xy, float) - U) @ e)
    pad = max(u0 - ur, 0.3) * (2 * math.pi / 360)         # 광선 사이의 틈만큼 가장자리를 놓쳤을 수 있다: 양옆으로 그만큼 넓게 잡는다
    l0, l1 = l0 - pad, l1 + pad
    u1 = max(u1, u0 + min(max(l1 - l0, 0.5), 0.8))        # 라이다는 앞면만 본다. 깊이는 폭만큼(0.5 ~ 0.8 m)으로 잡는다
    ua = ur + 0.4 if moving else max(ur + 0.25, u0 - 0.8)   # 움직이는 물체는 지금 바로 옆으로 비킨다
    ub = min(u1 + 0.8, L - 0.05)
    ua = min(ua, ub - 0.3)
    us = np.arange(ua, ub + 1e-6, 0.05)
    sides = []
    for sign in (1.0, -1.0):
        edge = l1 if sign > 0 else l0                     # 물체의 그쪽 가장자리
        best_c, best_l = 0.0, None
        for off in np.arange(0.03, 2.5, 0.03):
            lat = edge + sign * off
            pts = U[None, :] + us[:, None] * e[None, :] + lat * n[None, :]
            c_static = float(smap.clear(pts[:, 0], pts[:, 1]).min())
            if c_static <= 0.0 and off > 0.1:
                break
            c = min(c_static, off)
            if c > best_c:
                best_c, best_l = c, lat
        if best_l is None:
            continue
        key, ko = side_name(smap.phi, sign * n[0], sign * n[1])
        sides.append({"side": key, "ko": ko, "width": round(float(2 * best_c), 2),
                      "a": (U + ua * e + best_l * n).tolist(), "b": (U + ub * e + best_l * n).tolist()})
    info = {"u_robot": ur, "u_near": u0, "u_far": u1, "length": L, "width": l1 - l0,
            "lateral": (l0 + l1) / 2, "left_ko": side_name(smap.phi, n[0], n[1])[1]}
    return info, sides


def plen(poly):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(poly, poly[1:]))


def base_geometry(graph):
    """scene graph 에서 지점의 자리와 길의 모양을 꺼낸다: ({지점: (x, y)}, {(a, b): [점, ...]})"""
    places = {n["id"]: tuple(n["geometry"]["pose"][:2]) for n in graph["nodes"] if n["type"] == "place"}
    edges = {(e["from"], e["to"]): [tuple(p) for p in e["waypoints"]] for e in graph["edges"] if e["type"] == "reachable"}
    return places, edges


def route_polyline(geo, route):
    """지점 목록을 따라가는 꺾은선."""
    places, edges = geo
    poly = [places[route[0]]]
    for a, b in zip(route, route[1:]):
        if a == b:                                  # 같은 지점을 두 번 적은 길: 제자리다
            continue
        if (a, b) in edges:
            seg = edges[(a, b)]
        elif (b, a) in edges:
            seg = edges[(b, a)][::-1]
        else:
            raise KeyError(f"{a}-{b} 길의 모양이 없다")
        poly += seg[1:]
    return poly


def add_event(graph, geo, k, u_id, v_id, robot_xy, track, smap, needs_width):
    """본 물체를 scene graph 에 넣는다: 로봇이 있는 임시 지점 R{k}, 물체 obs_{k}, 막힌 길, 양옆 우회로의 두 끝 A{k}_*, B{k}_*.

    우회로는 물체 옆을 길과 나란히 지나는 곧은 줄이다. U 쪽 끝이 A, V 쪽 끝이 B 다: U - A - B - V. 모든 길이 곧아서,
    나중에 이 길들 위에서 또 다른 물체를 만나도 같은 방법으로 다시 비켜 갈 수 있다 (1차 실험에서는 B 하나만 두고 U-B 길을 꺾었다).

    graph 와 geo 는 고치지 않고 새것을 돌려준다. 돌려주는 것: (새 graph, 새 geo, 요약)
    요약에는 모델에 줄 글(event)과 채점에 쓸 값(moving, sides, 옳은 답)이 들어 있다.
    """
    g = copy.deepcopy(graph)
    places, edges = dict(geo[0]), dict(geo[1])
    vx, vy = velocity(track)
    moving = math.hypot(vx, vy) > MOVING
    info, sides = bypass_options(smap, places[u_id], places[v_id], robot_xy, track, moving)
    rid, oid = f"R{k}", f"obs_{k}"
    U, V = np.array(places[u_id]), np.array(places[v_id])
    e = (V - U) / info["length"]
    # 떠나온 곳이 로봇의 임시 지점이면(길 P-Q 위에 서 있다가 Q 로 가던 중) 그 지점은 곧 지워진다. 남는 것들은 그 길의 반대쪽 끝 P 에 잇는다
    root, root_xy = u_id, places[u_id]
    un = scene_graph.node(g, u_id)
    if un is not None and un.get("temporary") == "robot_position" and v_id in un.get("between", []):
        root = next(p for p in un["between"] if p != v_id)
        root_xy = places[root]

    # 지난번 임시 지점(로봇 자리)은 지운다
    old = {n["id"] for n in g["nodes"] if n.get("temporary") == "robot_position"} - {root}
    g["nodes"] = [n for n in g["nodes"] if n["id"] not in old]
    g["edges"] = [x for x in g["edges"] if x.get("from") not in old and x.get("to") not in old]
    places = {i: xy for i, xy in places.items() if i not in old}
    edges = {i: w for i, w in edges.items() if i[0] not in old and i[1] not in old}

    def place(pid, name, role, xy):
        g["nodes"].append({"id": pid, "type": "place", "name": name, "temporary": role,
                           "semantics": {"class": "place", "role": role, "room": "corridor"},
                           "geometry": {"pose": [round(xy[0], 3), round(xy[1], 3), 0.0], "yaw_deg": None}, "state": {},
                           "affordances": ["goto", "wait"], "uncertainty": {"level": "lidar_now", "note": "주행 중에 만든 임시 지점"}})
        places[pid] = (float(xy[0]), float(xy[1]))

    def path(a, b, poly, width=None, blocked=None):
        ed = {"type": "reachable", "from": a, "to": b, "via": None, "distance_m": round(plen(poly), 2), "verified": "lidar_now",
              "wide_enough": True, "waypoints": [[round(p[0], 3), round(p[1], 3)] for p in poly], "temporary": True}
        if width is not None:
            ed["width_m"] = width
            ed["wide_enough"] = bool(width >= needs_width)
        if blocked:
            ed["blocked_by"] = blocked
        g["edges"].append(ed)
        edges[(a, b)] = [tuple(p) for p in ed["waypoints"]]

    place(rid, "로봇이 지금 있는 자리 (임시 지점)", "robot_position", robot_xy)
    g["nodes"][-1]["between"] = [root, v_id]
    # 물체: 길 위의 자리를 U 에서부터의 거리로 적는다. 최근 1초의 자리 셋을 준다 (움직이는지는 모델이 본다)
    hist = track["hist"]
    track_view = []
    for ago in (1.0, 0.5, 0.0):
        h = min(hist, key=lambda p: abs((track["seen"] - p[0]) - ago))
        track_view.append({"sec_ago": ago, f"m_from_{root}": round(float((np.array(h[1:3]) - np.array(root_xy)) @ e), 2)})
    lat = info["lateral"]
    where = "길 가운데" if abs(lat) < 0.15 else f"길 가운데에서 {info['left_ko'] if lat > 0 else opposite(info['left_ko'])}으로 {abs(lat):.1f} m"
    depth = min(max(info["width"], 0.5), 0.8)              # 라이다는 앞면만 본다. 깊이는 bypass_options 와 같이 폭만큼(0.5 ~ 0.8 m)으로 잡는다
    face = np.array([float(track["pts"][:, 0].mean()), float(track["pts"][:, 1].mean())])
    center = face + e * depth / 2                          # 물체 가운데쯤 (앞면의 가운데에서 가던 방향으로 깊이의 절반)
    g["nodes"].append({"id": oid, "type": "object", "name": "지도에 없는 물체", "temporary": "obstacle",
                       "semantics": {"class": "unknown_obstacle", "room": "corridor"},
                       "geometry": {"center": [round(float(center[0]), 3), round(float(center[1]), 3), 0.0], "size_m": [round(info["width"], 2), round(depth, 2)]},
                       "observed": {"by": "lidar", "on_path": f"{root}-{v_id}", "width_m": round(info["width"], 2), "position": where,
                                    "ahead_of_robot_m": round(info["u_near"] - info["u_robot"], 1), "track": track_view}})
    for x in g["edges"]:
        if x["type"] == "reachable" and {x["from"], x["to"]} == {root, v_id}:
            x["blocked_by"] = oid
    path(rid, v_id, [robot_xy, places[v_id]], blocked=oid)
    path(rid, root, [robot_xy, root_xy])
    ok_sides = []
    for s in sides:
        aid, bid = f"A{k}_{s['side']}", f"B{k}_{s['side']}"
        place(aid, f"물체의 {s['ko']} 우회로, {root} 쪽 끝 (임시 우회 지점)", "bypass", s["a"])
        place(bid, f"물체의 {s['ko']} 우회로, {v_id} 쪽 끝 (임시 우회 지점)", "bypass", s["b"])
        path(rid, aid, [robot_xy, s["a"]], width=s["width"])
        path(root, aid, [root_xy, s["a"]], width=s["width"])
        path(aid, bid, [s["a"], s["b"]], width=s["width"])
        path(bid, v_id, [s["b"], places[v_id]], width=s["width"])
        s["a_id"], s["b_id"] = aid, bid
        if s["width"] >= needs_width:
            ok_sides.append(s)
    best = max(ok_sides, key=lambda s: s["width"])["side"] if ok_sides else None
    tie = [s["side"] for s in ok_sides if best and s["width"] >= max(x["width"] for x in ok_sides) - 0.10]
    m_from_root = float((center - np.array(root_xy)) @ e) - depth / 2
    event = (f"{root} 에서 {v_id} 로 가는 길 위에서 {v_id} 쪽으로 가던 중, 앞쪽 {info['u_near'] - info['u_robot']:.1f} m 에서 지도에 없는 물체 {oid} 를 라이다로 보았다. "
             f"로봇은 임시 지점 {rid} 에 있다. scene graph 에 {oid}, 막힌 길, 양옆 우회로의 임시 지점을 넣었다.")
    summary = {"event": event, "robot_place": rid, "obstacle": oid, "moving": moving, "speed": round(math.hypot(vx, vy), 2),
               "sides": [{"side": s["side"], "a": s["a_id"], "b": s["b_id"], "width": s["width"]} for s in sides], "best": best, "acceptable": tie,
               "ahead_m": round(info["u_near"] - info["u_robot"], 2), "edge": [root, v_id],
               "xy": [round(float(center[0]), 3), round(float(center[1]), 3)], "width": round(info["width"], 2), "depth": round(depth, 2),
               "m_from_u": round(m_from_root, 2), "where": where, "k": k}
    return g, (places, edges), summary


def footprint(pts, u_xy, v_xy, phi):
    """여러 자리에서 본 물체의 점들(지도 좌표, N×2)로 바닥 윤곽을 잰다 (3차 실험 뒤에 더한 것).

    라이다는 한 높이의 수평면만 보므로, 한자리에서는 물체의 앞면만 보인다. 로봇이 옆을 지나가면 옆면과 뒷면이 차례로 보인다:
    그 점들을 모으면 가로와 세로를 잴 수 있다. 상자는 길 U→V 에 맞춘다: width 는 길을 가로지르는 쪽, depth 는 길 방향.
    돌려주는 것: {"center", "width", "depth"(뒷면이나 옆면을 보지 못했으면 None), "faces": 본 면의 이름들, "m_from_u": 가까운 면까지 U 에서의 거리,
                  "lateral": 길 가운데에서 왼쪽으로의 치우침, "where": 그것을 말로, "points": 점의 수}
    """
    U, V = np.array(u_xy, float), np.array(v_xy, float)
    e = (V - U) / float(np.linalg.norm(V - U))
    n = np.array([-e[1], e[0]])
    rel = np.asarray(pts, float) - U
    pu, pl = rel @ e, rel @ n
    u0, u1 = (float(v) for v in np.percentile(pu, [1, 99]))
    l0, l1 = (float(v) for v in np.percentile(pl, [1, 99]))
    w, d = l1 - l0, u1 - u0
    near = 0.06                                            # 변에서 이 안에 있는 점을 그 면의 점으로 본다 (m)

    def covered(mask, along, lo, hi):
        """그 면의 점들이 변의 길이를 얼마나 덮는가 (0 ~ 1)."""
        if hi - lo < 0.05 or mask.sum() < 3:
            return 0.0
        cells = np.unique(np.floor((along[mask] - lo) / 0.05).astype(int))
        return float(len(cells)) / max(1.0, math.ceil((hi - lo) / 0.05))
    faces = []
    if covered(np.abs(pu - u0) < near, pl, l0, l1) >= 0.4:
        faces.append("front")
    if d >= 0.10 and covered(np.abs(pu - u1) < near, pl, l0, l1) >= 0.3:
        faces.append("back")
    if d >= 0.10 and covered(np.abs(pl - l1) < near, pu, u0, u1) >= 0.4:
        faces.append("left")
    if d >= 0.10 and covered(np.abs(pl - l0) < near, pu, u0, u1) >= 0.4:
        faces.append("right")
    deep = bool({"back", "left", "right"} & set(faces))     # 앞면만 보았으면 깊이는 모른다
    # 본 면의 자리는 그 면에 맞은 점들의 가운데값으로 다시 잡는다 (맨 바깥 점은 라이다 잡음만큼 밖으로 나가 있어, 그대로 쓰면 5 cm 쯤 크게 나온다)
    if "front" in faces:
        u0 = float(np.median(pu[np.abs(pu - u0) < near]))
    if "back" in faces:
        u1 = float(np.median(pu[np.abs(pu - u1) < near]))
    if "left" in faces:
        l1 = float(np.median(pl[np.abs(pl - l1) < near]))
    if "right" in faces:
        l0 = float(np.median(pl[np.abs(pl - l0) < near]))
    w, d = l1 - l0, u1 - u0
    lat = (l0 + l1) / 2
    left_ko = side_name(phi, n[0], n[1])[1]
    where = "길 가운데" if abs(lat) < 0.15 else f"길 가운데에서 {left_ko if lat > 0 else opposite(left_ko)}으로 {abs(lat):.1f} m"
    cu = (u0 + u1) / 2 if deep else u0
    center = U + cu * e + lat * n
    return {"center": [round(float(center[0]), 3), round(float(center[1]), 3)], "width": round(w, 2), "depth": round(d, 2) if deep else None, "faces": faces,
            "m_from_u": round(u0, 2), "lateral": round(lat, 2), "where": where, "points": int(len(rel))}


def look_for(scan, xy, width, near=0.5, far=3.5):
    """기억해 둔 물체의 자리를 지금 라이다로 본 결과: "there"(있다) | "gone"(그 자리가 비어 뒤가 보인다) | None(멀거나 가려져 알 수 없다).

    xy 는 물체 가운데쯤, width 는 폭. 그 자리를 지나는 광선들이 어디에 맞았는지 본다."""
    x, y, yaw = scan["pose"]
    lx, ly = x + LIDAR_X * math.cos(yaw), y + LIDAR_X * math.sin(yaw)
    dx, dy = xy[0] - lx, xy[1] - ly
    d = math.hypot(dx, dy)
    if not near < d < far:
        return None
    r = np.asarray(scan["ranges"], float)
    step = 2 * math.pi / len(r)
    m = max(1, int(math.atan2(max(0.08, width / 2 - 0.08), d) / step))
    c = int(round((math.atan2(dy, dx) - yaw) / step))
    rr = r[[(c + k) % len(r) for k in range(-m, m + 1)]]
    through = (rr <= 0.05) | (rr > d + 0.5)                # 맞은 것이 없거나(0) 그 자리보다 훨씬 뒤에 맞았다
    hidden = (rr > 0.05) & (rr < d - 0.7)                  # 그 자리보다 훨씬 앞에서 다른 것에 막혔다
    if hidden.mean() > 0.4:
        return None
    if through.mean() >= 0.8:
        return "gone"
    if ((rr > 0.05) & ~through & ~hidden).mean() >= 0.5:
        return "there"
    return None


def opposite(ko):
    return {"동쪽": "서쪽", "서쪽": "동쪽", "남쪽": "북쪽", "북쪽": "남쪽"}[ko]
