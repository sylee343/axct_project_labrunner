#!/usr/bin/env python3
"""환경의 3D scene graph 를 만든다. 실행은 build_site.sh 가 한다 (build_site.py 가 끝에 이 파일의 build 를 부른다).

3D scene graph: 건물 → 층 → 방 → (문, 지점, 물체) 와 로봇을 마디(node)로, 그 사이의 관계를 선(edge)으로 적은 것이다.
언어 모델(LLM)이 "1014호에 물건을 가져다 두고 와" 같은 말을 실행 계획으로 바꿀 때 읽는 세계 지식이고,
계획이 말이 되는지(없는 방, 닫힌 문, 이어지지 않은 길) 검사할 때도 쓴다.

마디 하나에 적는 것은 강의(ct-05, "Anatomy of an Actionable Twin")의 층을 따른다.
  geometry      어디에 어떤 모양으로 있는가 (지도 좌표의 자리, 크기, 바닥 모양. 단위 m, Z 가 위)
  semantics     무엇인가 (종류, 역할, 다른 이름)
  state         지금 어떤가 (문이 열렸는가, 로봇이 어디 있는가). 언제 무엇으로 안 값인지 함께 적는다
  affordances   무엇을 할 수 있는가 (지나가기, 물건 싣고 내리기 등)
  uncertainty   얼마나 믿을 수 있는가 (잰 값 / 추정 / 가정)
  prim          같은 것을 가리키는 USD 의 경로
선의 종류
  part_of       위계 (층은 건물의, 방은 층의, 문·지점·물체는 방의 일부)
  connected_to  문이 잇는 두 방
  reachable     로봇이 갈 수 있는 지점과 지점 (거리, 지나는 문, 가장 좁은 여유, 실제로 가 본 길인가)
  at            로봇이 있는 지점

만드는 것 (twin/sites/이름/)
  scene_graph.json       전체 그래프
  scene_graph_llm.json   언어 모델에 넣는 줄인 모양 (llm_view 의 결과)
  scene_graph.usda       같은 그래프를 USD 로 적은 층. site.usda 가 하위 층으로 불러온다 (/Site/SceneGraph)
  scene_graph.png        지도 위에 그린 그림

다른 프로그램에서 쓰기
  from scene_graph import load, llm_view, shortest_path, check_route
"""
import heapq
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROBOT_MARGIN = 0.10        # m, 로봇 몸체 옆으로 더 있어야 하는 여유
STATE_KO = {"open": "열림", "closed": "닫힘", "ajar": "조금 열림"}


def to_world(s, t, phi):
    c, n = math.cos(phi), math.sin(phi)
    return s * c - t * n, s * n + t * c


def to_site(x, y, phi):
    c, n = math.cos(phi), math.sin(phi)
    return x * c + y * n, -x * n + y * c


def r3(v):
    return round(float(v), 3)


def seg_dist(px, py, ax, ay, bx, by):
    ex, ey = bx - ax, by - ay
    L2 = ex * ex + ey * ey
    t = max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / L2)) if L2 else 0.0
    return math.hypot(px - ax - t * ex, py - ay - t * ey)


def inside(poly, x, y):
    sign = 0
    for i in range(len(poly)):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % len(poly)]
        c = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(c) < 1e-12:
            continue
        if sign == 0:
            sign = 1 if c > 0 else -1
        elif (c > 0) != (sign > 0):
            return False
    return True


def solid_distance(solids, x, y):
    """(x, y) 에서 가장 가까운 벽·문짝·가구까지의 거리. 그 속이면 0."""
    best = math.inf
    for p in solids:
        if "poly" in p:
            q = p["poly"]
            if inside(q, x, y):
                return 0.0
            best = min(best, min(seg_dist(x, y, *q[i], *q[(i + 1) % len(q)]) for i in range(len(q))))
        else:
            best = min(best, max(0.0, math.hypot(x - p["c"][0], y - p["c"][1]) - p["r"]))
    return best


def polyline_length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def build_graph(site, model):
    phi = math.radians(site["frame"]["yaw_deg"])
    sem = site.get("semantics", {})
    seen = sem.get("observed", "")
    H = site["wall"]["height_m"]
    door_h = site["door"]["height_m"]
    robot = sem.get("robot", {"id": "robot", "name": "robot", "at": None, "footprint_m": [0.138, 0.178], "skills": [], "cannot": []})
    need = robot["footprint_m"][1] + 2 * ROBOT_MARGIN          # 로봇이 지나가려면 필요한 폭
    nodes, edges = [], []

    def W(s, t):
        x, y = to_world(s, t, phi)
        return [r3(x), r3(y)]

    def rect_poly(r):
        return [W(r[0], r[1]), W(r[2], r[1]), W(r[2], r[3]), W(r[0], r[3])]

    # ── 건물, 층 ──
    b, f = sem.get("building", {"id": "building", "name": "건물"}), sem.get("floor", {"id": "floor", "name": "층"})
    nodes.append({"id": b["id"], "type": "building", "name": b["name"], "semantics": {"class": "building"},
                  "uncertainty": {"note": b.get("note", "")}, "prim": "/Site"})
    nodes.append({"id": f["id"], "type": "floor", "name": f["name"], "semantics": {"class": "floor"},
                  "geometry": {"z": 0.0, "height_m": H}, "uncertainty": {"note": f.get("note", "")}, "prim": "/Site/Structure"})
    edges.append({"type": "part_of", "from": f["id"], "to": b["id"]})

    # ── 방 ──
    space_rects = {}
    for sp in site["spaces"]:
        rs = sp["rects"]
        space_rects[sp["id"]] = rs
        main = max(rs, key=lambda r: abs((r[2] - r[0]) * (r[3] - r[1])))
        name = sp["name"] + ("호" if sp.get("class") == "lab" and not sp["name"].endswith("호") else "")
        nodes.append({
            "id": sp["id"], "type": "room", "name": name,
            "semantics": {"class": sp.get("class", sp["kind"]), "aliases": sp.get("aliases", [])},
            "geometry": {"center": W((main[0] + main[2]) / 2, (main[1] + main[3]) / 2) + [r3(H / 2)],
                         "size_m": [r3(abs(main[2] - main[0])), r3(abs(main[3] - main[1])), r3(H)],
                         "area_m2": round(sum(abs((r[2] - r[0]) * (r[3] - r[1])) for r in rs), 1),
                         "footprint": [rect_poly(r) for r in rs]},
            "state": {"explored": sp.get("explored", ""), "stamp": seen, "by": "lidar map"},
            "affordances": ["enter"],
            "uncertainty": {"level": "assumed_in_part" if sp.get("assumed") else "measured", "assumed": sp.get("assumed", {}), "note": sp.get("note", "")},
            "prim": f"/Site/SceneGraph/{sp['id']}"})
        edges.append({"type": "part_of", "from": sp["id"], "to": f["id"]})

    def room_of(s, t):
        for rid, rs in space_rects.items():
            if any(min(r[0], r[2]) - 0.05 <= s <= max(r[0], r[2]) + 0.05 and min(r[1], r[3]) - 0.05 <= t <= max(r[1], r[3]) + 0.05 for r in rs):
                return rid
        return None

    # ── 문 ──
    corridor = next((sp["id"] for sp in site["spaces"] if sp.get("class", sp["kind"]) == "corridor"), None)
    cr = max(space_rects[corridor], key=lambda r: abs((r[2] - r[0]) * (r[3] - r[1]))) if corridor else None
    mid_s = (cr[0] + cr[2]) / 2 if cr else 0.0
    doors = []

    def add_unknown_room(lt):
        if not any(n["id"] == lt["id"] for n in nodes):
            nodes.append({"id": lt["id"], "type": "room", "name": lt["name"], "semantics": {"class": "unknown", "aliases": []},
                          "state": {"explored": "들어가 보지 않음. 문만 봄", "stamp": seen, "by": "lidar map"}, "affordances": [],
                          "uncertainty": {"level": "unknown", "note": "문 너머는 지도에 없다"}, "prim": f"/Site/SceneGraph/{lt['id']}"})
            edges.append({"type": "part_of", "from": lt["id"], "to": f["id"]})

    def add_door(nid, name, cs, ct, width, connects, state, open_deg, prim_geo, note, swing=""):
        clear = width if state == "open" else 0.0
        ok = state == "open" and clear >= need
        nodes.append({
            "id": nid, "type": "door", "name": name, "semantics": {"class": "door", "connects": connects, "swing": swing},
            "geometry": {"center": W(cs, ct) + [r3(door_h / 2)], "size_m": [r3(width), r3(door_h)], "normal_yaw_deg": r3(site["frame"]["yaw_deg"])},
            "state": {"door": state, "open_deg": open_deg, "clear_width_m": r3(clear), "passable": ok, "stamp": seen, "by": "lidar map"},
            "affordances": ["traverse"] if ok else [],
            "uncertainty": {"level": "measured" if state != "ajar" else "estimated", "note": note},
            "prim": f"/Site/SceneGraph/{nid}", "prim_geometry": prim_geo})
        for c in connects:
            edges.append({"type": "connected_to", "from": nid, "to": c})
        edges.append({"type": "part_of", "from": nid, "to": f["id"]})
        doors.append({"id": nid, "s": cs, "t": ct, "connects": connects, "passable": ok})

    for d in site["doors"]:
        r = d["rect"]
        other = next((c for c in d.get("connects", []) if c != corridor), None)
        other_name = next((n["name"] for n in nodes if n["id"] == other), d.get("name", ""))
        add_door(d.get("node", "door_" + d["id"]), f"{other_name} 문", (r[0] + r[2]) / 2, (r[1] + r[3]) / 2, abs(r[3] - r[1]),
                 d.get("connects", []), d.get("state", "open"), d.get("open_deg"),
                 f"/Site/Structure/Doors/leaf_{d['id']}" if d.get("leaf") else None, d.get("note", ""), d.get("swing", ""))
    for q in site.get("panels", []):
        if q.get("leads_to"):
            add_unknown_room(q["leads_to"])
            r = q["rect"]
            add_door(q.get("node", q["id"]), f"{q['leads_to']['name']} 문", (r[0] + r[2]) / 2, (r[1] + r[3]) / 2, abs(r[3] - r[1]),
                     [corridor, q["leads_to"]["id"]], q.get("state", "closed"), 0, f"/Site/Structure/Doors/{q['id']}", q.get("note", ""))
    for lf in site.get("leaves", []):
        if lf.get("leads_to"):
            add_unknown_room(lf["leads_to"])
            c = lf.get("door_center", [(lf["from"][0] + lf["to"][0]) / 2, (lf["from"][1] + lf["to"][1]) / 2])
            add_door(lf.get("node", lf["id"]), f"{lf['leads_to']['name']} 문", c[0], c[1], lf.get("door_width_m", 0.9),
                     [corridor, lf["leads_to"]["id"]], lf.get("state", "ajar"), lf.get("open_deg"), f"/Site/Structure/Doors/{lf['id']}", lf.get("note", ""))

    # ── 지점 ──
    places = {}

    def add_place(pid, name, s, t, yaw, room, role, handoff, source, note=""):
        x, y = to_world(s, t, phi)
        places[pid] = {"s": s, "t": t, "x": x, "y": y, "room": room}
        nodes.append({"id": pid, "type": "place", "name": name, "semantics": {"class": "place", "role": role, "room": room},
                      "geometry": {"pose": [r3(x), r3(y), 0.0], "yaw_deg": None if yaw is None else r3(math.degrees(yaw))},
                      "state": {}, "affordances": ["goto", "wait"] + (["load", "unload"] if handoff else []),
                      "uncertainty": {"level": source, "note": note},
                      "prim": f"/Site/SceneGraph/{pid}", "prim_geometry": f"/Site/Places/{pid}" if source == "taught" else None})
        edges.append({"type": "part_of", "from": pid, "to": room})

    psem = sem.get("places", {})
    for t_ in model.get("places", []):
        if t_["kind"] != "place":
            continue
        s, t = to_site(t_["x"], t_["y"], phi)
        ps = psem.get(t_["id"], {})
        add_place(t_["id"], ps.get("name", t_.get("name") or t_["id"]), s, t, t_.get("yaw"), room_of(s, t), ps.get("role", "waypoint"),
                  bool(ps.get("handoff")), "taught", ps.get("note", "주행 중 버튼으로 표시한 자리"))
    for d in doors:                                         # 복도 쪽 문 앞 지점 (복도 가운데 줄 위)
        if corridor in d["connects"] and d["passable"]:
            other = next(c for c in d["connects"] if c != corridor)
            oname = next(n["name"] for n in nodes if n["id"] == other)
            add_place("C_" + d["id"].replace("door_", ""), f"복도, {oname} 문 앞", mid_s, d["t"], None, corridor, "waypoint", False, "derived",
                      "문 가운데에서 복도 가운데 줄로 내린 자리")
    for e in sem.get("extra_places", []):
        add_place(e["id"], e["name"], e["at"][0], e["at"][1], None, e.get("space") or room_of(*e["at"]), e.get("role", "waypoint"),
                  bool(e.get("handoff")), "derived", e.get("note", ""))

    # ── 물체 ──
    solids = [p for p in model["prims"] if p["kind"] in ("wall", "wall_assumed", "leaf", "panel", "object", "scanned")]
    for o in site.get("objects", []):
        x, y = to_world(o["center"][0], o["center"][1], phi)
        room = room_of(*o["center"])
        nodes.append({"id": o["id"], "type": "object", "name": o.get("name", "둥근 물체"),
                      "semantics": {"class": o.get("class", "round_object"), "movable": False, "room": room},
                      "geometry": {"center": [r3(x), r3(y), r3(o["height_m"] / 2)], "size_m": [r3(2 * o["radius_m"]), r3(2 * o["radius_m"]), r3(o["height_m"])]},
                      "state": {"stamp": seen, "by": "lidar map"}, "affordances": [],
                      "uncertainty": {"level": "measured", "note": o.get("note", "")}, "prim": f"/Site/SceneGraph/{o['id']}",
                      "prim_geometry": f"/Site/Structure/Objects/{o['id']}"})
        edges.append({"type": "part_of", "from": o["id"], "to": room})
    for so in site.get("solids", []):
        r = so["rect"]
        room = corridor
        nodes.append({"id": so["id"], "type": "object", "name": "벽에서 나온 덩어리",
                      "semantics": {"class": "wall_protrusion", "movable": False, "room": room},
                      "geometry": {"center": W((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) + [r3(H / 2)], "size_m": [r3(abs(r[2] - r[0])), r3(abs(r[3] - r[1])), r3(H)]},
                      "state": {"stamp": seen, "by": "lidar map"}, "affordances": [],
                      "uncertainty": {"level": "measured", "note": so.get("note", "")}, "prim": f"/Site/SceneGraph/{so['id']}"})
        edges.append({"type": "part_of", "from": so["id"], "to": room})
    # 지도에서 온 가구 상자는 가까운 것끼리 묶어 물체 하나로 본다
    sc = [p for p in model["prims"] if p["kind"] == "scanned"]
    parent = list(range(len(sc)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def box(p):
        xs, ys = [q[0] for q in p["poly"]], [q[1] for q in p["poly"]]
        return min(xs), min(ys), max(xs), max(ys)

    bx = [box(p) for p in sc]
    for i in range(len(sc)):
        for j in range(i + 1, len(sc)):
            gx = max(bx[i][0] - bx[j][2], bx[j][0] - bx[i][2], 0.0)
            gy = max(bx[i][1] - bx[j][3], bx[j][1] - bx[i][3], 0.0)
            if math.hypot(gx, gy) < 0.30:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(sc)):
        groups.setdefault(find(i), []).append(i)
    k = 0
    for members in sorted(groups.values(), key=lambda m: (min(bx[i][1] for i in m), min(bx[i][0] for i in m))):
        x0, y0 = min(bx[i][0] for i in members), min(bx[i][1] for i in members)
        x1, y1 = max(bx[i][2] for i in members), max(bx[i][3] for i in members)
        if max(x1 - x0, y1 - y0) < 0.25:
            continue                                        # 아주 작은 조각은 마디로 만들지 않는다 (환경에는 상자로 남아 있다)
        k += 1
        h = sc[members[0]]["z"][1]
        room = room_of(*to_site((x0 + x1) / 2, (y0 + y1) / 2, phi))
        nodes.append({"id": f"furniture_{k}", "type": "object", "name": f"가구로 보이는 것 {k}",
                      "semantics": {"class": "unknown_furniture", "movable": None, "room": room},
                      "geometry": {"center": [r3((x0 + x1) / 2), r3((y0 + y1) / 2), r3(h / 2)], "size_m": [r3(x1 - x0), r3(y1 - y0), r3(h)]},
                      "state": {"stamp": seen, "by": "lidar map"}, "affordances": [],
                      "uncertainty": {"level": "estimated", "note": "라이다가 바닥에서 18 cm 높이로 본 윤곽. 종류와 높이는 모른다"},
                      "prim": f"/Site/SceneGraph/furniture_{k}", "prim_geometry": [f"/Site/Scanned/{sc[i]['id']}" for i in members]})
        edges.append({"type": "part_of", "from": f"furniture_{k}", "to": room})

    # ── 갈 수 있는 길 ──
    route = model.get("route", [])

    def off_route(x, y):
        return min((seg_dist(x, y, *a, *b) for a, b in zip(route, route[1:])), default=math.inf)

    def add_path(a, b, door=None):
        pa, pb = places[a], places[b]
        pts = [(pa["x"], pa["y"])]
        if door is not None:
            pts.append(to_world(door["s"], door["t"], phi))
        pts.append((pb["x"], pb["y"]))
        clear, far = math.inf, 0.0
        for (ax, ay), (bx_, by_) in zip(pts, pts[1:]):
            n = max(2, int(math.hypot(bx_ - ax, by_ - ay) / 0.05))
            for i in range(n + 1):
                x, y = ax + (bx_ - ax) * i / n, ay + (by_ - ay) * i / n
                clear = min(clear, solid_distance(solids, x, y))
                far = max(far, off_route(x, y))
        ok = clear >= robot["footprint_m"][1] / 2 + 0.03
        edges.append({"type": "reachable", "from": a, "to": b, "via": door["id"] if door else None, "distance_m": round(polyline_length(pts), 2),
                      "min_clearance_m": round(clear, 2), "wide_enough": ok,
                      "verified": "driven" if far <= 0.40 else "observed",
                      "waypoints": [[r3(x), r3(y)] for x, y in pts]})

    for d in doors:
        if not d["passable"] or corridor not in d["connects"]:
            continue
        other = next(c for c in d["connects"] if c != corridor)
        inner = [p for p, v in places.items() if v["room"] == other]
        outer = "C_" + d["id"].replace("door_", "")
        if inner and outer in places:
            best = min(inner, key=lambda p: math.hypot(places[p]["s"] - d["s"], places[p]["t"] - d["t"]))
            add_path(best, outer, d)
    chain = sorted((p for p, v in places.items() if v["room"] == corridor), key=lambda p: places[p]["t"])
    for a, b in zip(chain, chain[1:]):
        add_path(a, b)

    # ── 로봇 ──
    at = robot.get("at")
    pose = [r3(places[at]["x"]), r3(places[at]["y"]), 0.0] if at in places else None
    nodes.append({"id": robot["id"], "type": "agent", "name": robot.get("name", "robot"),
                  "semantics": {"class": "mobile_robot", "model": robot.get("model", "")},
                  "geometry": {"pose": pose, "size_m": robot["footprint_m"] + [robot.get("height_m", 0.19)]},
                  "state": {"at": at, "carrying": None, "stamp": seen, "by": "simulation start"},
                  "affordances": robot.get("skills", []),
                  "constraints": {"needs_width_m": r3(need), "max_speed_mps": robot.get("max_speed_mps"), "cannot": robot.get("cannot", [])},
                  "uncertainty": {"level": "measured"}, "prim": "/World/robot"})
    if at in places:
        edges.append({"type": "at", "from": robot["id"], "to": at})

    counts = {}
    for n in nodes:
        counts[n["type"]] = counts.get(n["type"], 0) + 1
    return {"name": site["name"], "title": site.get("title", site["name"]), "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "frame": {"id": "map", "unit": "m", "up": "z", "source_map": site["map"], "site_yaw_deg": site["frame"]["yaw_deg"],
                      "note": "좌표는 로봇의 지도 좌표다. USD 환경(site.usda)의 세계 좌표와 같다"},
            "layers": ["building", "floor", "room", "door", "place", "object", "agent"],
            "counts": counts, "nodes": nodes, "edges": edges}


# ── 그래프를 쓰는 쪽 ──
def load(site):
    """scene_graph.json 을 읽는다. site 는 환경 이름이나 폴더."""
    d = Path(site) if Path(site).is_dir() else ROOT / "twin" / "sites" / site
    return json.loads((d / "scene_graph.json").read_text(encoding="utf-8"))


def node(graph, nid):
    return next((n for n in graph["nodes"] if n["id"] == nid), None)


def llm_view(graph, state=None):
    """언어 모델에 넣는 줄인 모양. state 로 지금 상태를 덮어쓴다: {"robot": {"at": "P2", "carrying": "서류"}, "doors": {"door_1014": "closed"}}"""
    state = state or {}
    by = {n["id"]: n for n in graph["nodes"]}
    door_state = {n["id"]: n["state"]["door"] for n in graph["nodes"] if n["type"] == "door"}
    door_state.update(state.get("doors", {}))
    rooms, doors, places, objects = [], [], [], []
    for n in graph["nodes"]:
        if n["type"] == "room":
            r = {"id": n["id"], "name": n["name"], "class": n["semantics"]["class"], "explored": n["state"]["explored"]}
            if n["semantics"].get("aliases"):
                r["aliases"] = n["semantics"]["aliases"]
            rooms.append(r)
        elif n["type"] == "door":
            st = door_state[n["id"]]
            ok = st == "open" and (n["state"]["clear_width_m"] or n["geometry"]["size_m"][0]) >= by_robot_width(graph)
            doors.append({"id": n["id"], "name": n["name"], "between": n["semantics"]["connects"], "state": st, "passable": bool(ok)})
        elif n["type"] == "place":
            p = {"id": n["id"], "name": n["name"], "room": n["semantics"]["room"], "role": n["semantics"]["role"]}
            if "load" in n["affordances"]:
                p["handoff"] = True
            places.append(p)
        elif n["type"] == "object" and n["semantics"]["class"] != "wall_protrusion":
            o = {"id": n["id"], "name": n["name"], "class": n["semantics"]["class"], "room": n["semantics"]["room"]}
            if n.get("observed"):                  # 주행 중에 라이다로 새로 본 물체 (exp/world.py 가 넣는다)
                o["observed"] = n["observed"]
            objects.append(o)
    furn = {}
    for o in [o for o in objects if o["class"] == "unknown_furniture"]:
        furn[o["room"]] = furn.get(o["room"], 0) + 1
    objects = [o for o in objects if o["class"] != "unknown_furniture"] + \
              [{"class": "unknown_furniture", "room": r, "count": c, "name": "가구로 보이는 것 (종류 모름)"} for r, c in furn.items()]
    passable = {d["id"]: d["passable"] for d in doors}
    paths = []
    for e in graph["edges"]:
        if e["type"] != "reachable":
            continue
        p = {"from": e["from"], "to": e["to"], "via_door": e["via"], "m": e["distance_m"], "verified": e["verified"],
             "open": bool(e["wide_enough"] and not e.get("blocked_by") and (e["via"] is None or passable.get(e["via"], False)))}
        if e.get("blocked_by"):                    # 주행 중에 본 물체가 막은 길
            p["blocked_by"] = e["blocked_by"]
        if "width_m" in e:                         # 주행 중에 라이다로 잰 임시 우회로의 폭
            p["width_m"] = e["width_m"]
        paths.append(p)
    rb = next(n for n in graph["nodes"] if n["type"] == "agent")
    robot = {"id": rb["id"], "at": rb["state"]["at"], "carrying": rb["state"]["carrying"], "skills": rb["affordances"],
             "cannot": rb["constraints"]["cannot"], "max_speed_mps": rb["constraints"]["max_speed_mps"]}
    robot.update(state.get("robot", {}))
    floor = next((n["name"] for n in graph["nodes"] if n["type"] == "floor"), "")
    return {"site": graph["title"], "floor": floor, "rooms": rooms, "doors": doors, "places": places, "paths": paths, "objects": objects, "robot": robot,
            "notes": ["paths 는 양쪽으로 갈 수 있다", "verified 가 driven 이면 실제 로봇이 지나간 길, observed 면 라이다로 보기만 한 길이다",
                      "handoff 가 있는 지점에서만 사람이 물건을 싣거나 내릴 수 있다"]}


def by_robot_width(graph):
    rb = next(n for n in graph["nodes"] if n["type"] == "agent")
    return rb["constraints"]["needs_width_m"]


def _open_edges(graph, state=None):
    view = llm_view(graph, state)
    return [(p["from"], p["to"], p["m"], p["via_door"]) for p in view["paths"] if p["open"]]


def shortest_path(graph, a, b, state=None):
    """지점 a 에서 b 까지 가장 짧은 길. (지점 목록, 거리 m, 지나는 문 목록) 또는 None."""
    adj = {}
    for u, v, m, door in _open_edges(graph, state):
        adj.setdefault(u, []).append((v, m, door))
        adj.setdefault(v, []).append((u, m, door))
    best, heap = {a: (0.0, None, None)}, [(0.0, a)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == b:
            break
        if d > best[u][0]:
            continue
        for v, m, door in adj.get(u, []):
            if v not in best or d + m < best[v][0]:
                best[v] = (d + m, u, door)
                heapq.heappush(heap, (d + m, v))
    if b not in best:
        return None
    seq, via, u = [b], [], b
    while best[u][1] is not None:
        if best[u][2]:
            via.append(best[u][2])
        u = best[u][1]
        seq.append(u)
    return seq[::-1], round(best[b][0], 2), via[::-1]


def check_route(graph, route, state=None):
    """지점 목록이 실제로 이어진 길인지 본다. (참/거짓, 까닭)"""
    ids = {n["id"] for n in graph["nodes"] if n["type"] == "place"}
    for p in route:
        if p not in ids:
            return False, f"그래프에 없는 지점: {p}"
    ok = {(u, v) for u, v, _m, _d in _open_edges(graph, state)}
    for a, b in zip(route, route[1:]):
        if a != b and (a, b) not in ok and (b, a) not in ok:
            return False, f"{a} 에서 {b} 로 바로 가는 열린 길이 없다"
    return True, ""


def route_detours(graph, route, state=None):
    """길에 들어 있는 쓸데없는 들름: 이어진 세 지점 a, b, c 에서 a 와 c 를 바로 잇는 열린 길이 있고 그쪽이 더 짧은데 b 를 거쳐 가는 곳.
    (a, b, c) 의 목록을 준다. 주행 중에 만든 임시 지점 때문에 생긴다: 로봇의 자리 R 에서 우회로로 바로 갈 수 있는데 떠나온 지점으로 되돌아가는 길 등."""
    d = {}
    for u, v, m, _door in _open_edges(graph, state):
        d[(u, v)] = d[(v, u)] = m
    return [(a, b, c) for a, b, c in zip(route, route[1:], route[2:])
            if (a, c) in d and (a, b) in d and (b, c) in d and d[(a, c)] + 0.05 < d[(a, b)] + d[(b, c)]]


# ── 내보내기 ──
def write_usd(path, graph):
    """그래프를 USD 의 한 층으로 적는다. 마디는 /Site/SceneGraph 아래 Xform, 선은 관계(rel)다."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.OverridePrim("/Site")
    sg = UsdGeom.Scope.Define(stage, "/Site/SceneGraph")
    sg.GetPrim().SetMetadata("comment", "3D scene graph of this environment (semantics layer). Nodes are Xforms, edges are relationships. "
                                        "Generated by twin/scene_graph.py; the same graph is in scene_graph.json.")
    S = Sdf.ValueTypeNames
    for n in graph["nodes"]:
        x = UsdGeom.Xform.Define(stage, f"/Site/SceneGraph/{n['id']}")
        prim = x.GetPrim()
        g = n.get("geometry", {})
        c = g.get("center") or g.get("pose")
        if c:
            UsdGeom.XformCommonAPI(x).SetTranslate(Gf.Vec3d(*c))
        if g.get("yaw_deg") is not None:
            UsdGeom.XformCommonAPI(x).SetRotate(Gf.Vec3f(0.0, 0.0, g["yaw_deg"]))
        prim.CreateAttribute("labrunner:type", S.String).Set(n["type"])
        prim.CreateAttribute("labrunner:name", S.String).Set(n["name"])
        prim.CreateAttribute("labrunner:class", S.String).Set(n["semantics"].get("class", ""))
        if n["semantics"].get("role"):
            prim.CreateAttribute("labrunner:role", S.String).Set(n["semantics"]["role"])
        if n["semantics"].get("aliases"):
            prim.CreateAttribute("labrunner:aliases", S.StringArray).Set(n["semantics"]["aliases"])
        if g.get("size_m"):
            prim.CreateAttribute("labrunner:size_m", S.DoubleArray).Set([float(v) for v in g["size_m"]])
        st = n.get("state", {})
        for key, typ in (("door", S.String), ("at", S.String), ("explored", S.String), ("stamp", S.String)):
            if st.get(key):
                prim.CreateAttribute(f"labrunner:state:{key}", typ).Set(st[key])
        if "passable" in st:
            prim.CreateAttribute("labrunner:state:passable", S.Bool).Set(bool(st["passable"]))
        if st.get("clear_width_m") is not None:
            prim.CreateAttribute("labrunner:state:clear_width_m", S.Double).Set(float(st["clear_width_m"]))
        if n.get("affordances"):
            prim.CreateAttribute("labrunner:affordances", S.StringArray).Set(n["affordances"])
        prim.CreateAttribute("labrunner:uncertainty", S.String).Set(n.get("uncertainty", {}).get("level", ""))
        geo = n.get("prim_geometry")
        if geo:
            prim.CreateRelationship("labrunner:geometry").SetTargets([Sdf.Path(p) for p in ([geo] if isinstance(geo, str) else geo)])
    rels = {}
    for e in graph["edges"]:
        name = {"part_of": "partOf", "connected_to": "connectedTo", "reachable": "reachable", "at": "at"}[e["type"]]
        rels.setdefault((e["from"], name), []).append(e["to"])
        if e["type"] == "reachable":
            rels.setdefault((e["to"], name), []).append(e["from"])
    for (src, name), targets in rels.items():
        p = stage.GetPrimAtPath(f"/Site/SceneGraph/{src}")
        if p:
            p.CreateRelationship(f"labrunner:{name}").SetTargets([Sdf.Path(f"/Site/SceneGraph/{t}") for t in targets])
    stage.GetRootLayer().Export(str(path))


def draw(path, graph, model):
    """지도 위에 그래프를 그린다 (한글 이름을 적으려고 Pillow 를 쓴다)."""
    from PIL import Image, ImageDraw, ImageFont

    font_file = next((f for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", str(Path.home() / ".fonts/NotoSansCJK-Regular.ttc"))
                      if Path(f).exists()), None)

    def font(size):
        return ImageFont.truetype(font_file, size) if font_file else ImageFont.load_default()

    rho = math.radians(model.get("view_rotate_deg", 0))
    cr, sr = math.cos(rho), math.sin(rho)
    b = model["bounds"]
    cs = [(x * cr - y * sr, x * sr + y * cr) for x, y in ((b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3]))]
    u0, u1 = min(c[0] for c in cs) - 0.6, max(c[0] for c in cs) + 0.6
    v0, v1 = min(c[1] for c in cs) - 0.6, max(c[1] for c in cs) + 0.6
    S, side = 62.0, 430
    w, h = int((u1 - u0) * S) + side, max(int((v1 - v0) * S), 900)
    img = Image.new("RGB", (w, h), (245, 246, 250))
    dr = ImageDraw.Draw(img, "RGBA")

    def px(x, y):
        return side + (x * cr - y * sr - u0) * S, (v1 - (x * sr + y * cr)) * S

    fill = {"floor_corridor": (255, 255, 255), "floor_room": (250, 243, 228), "floor_unknown": (236, 236, 240), "wall": (150, 156, 170),
            "wall_assumed": (178, 200, 226), "leaf": (168, 100, 42), "panel": (168, 100, 42), "scanned": (226, 190, 110), "object": (60, 150, 100)}
    for kinds in (("floor_corridor", "floor_room", "floor_unknown"), ("wall", "wall_assumed", "scanned", "leaf", "panel", "object")):
        for p in model["prims"]:
            if p["kind"] not in kinds:
                continue
            if "poly" in p:
                dr.polygon([px(x, y) for x, y in p["poly"]], fill=fill[p["kind"]])
            else:
                x, y = px(*p["c"])
                dr.ellipse([x - p["r"] * S, y - p["r"] * S, x + p["r"] * S, y + p["r"] * S], fill=fill[p["kind"]])
    by = {n["id"]: n for n in graph["nodes"]}

    def at(n):
        g = n.get("geometry", {})
        c = g.get("pose") or g.get("center")
        return px(c[0], c[1]) if c else None

    # 갈 수 있는 길
    for e in graph["edges"]:
        if e["type"] != "reachable":
            continue
        pts = [px(x, y) for x, y in e["waypoints"]]
        col = (29, 78, 216, 255) if e["verified"] == "driven" else (29, 78, 216, 120)
        if e["verified"] == "driven":
            dr.line(pts, fill=col, width=4)
        else:
            for a, c in zip(pts, pts[1:]):                  # 가 보지 않은 길은 점선
                n = max(2, int(math.hypot(c[0] - a[0], c[1] - a[1]) / 14))
                for i in range(0, n, 2):
                    dr.line([(a[0] + (c[0] - a[0]) * i / n, a[1] + (c[1] - a[1]) * i / n),
                             (a[0] + (c[0] - a[0]) * (i + 1) / n, a[1] + (c[1] - a[1]) * (i + 1) / n)], fill=col, width=4)
        mx, my = (pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2
        if len(pts) == 2:
            dr.text((mx + 6, my - 20), f"{e['distance_m']} m", font=font(15), fill=(29, 78, 216))
    # 방 이름
    for n in graph["nodes"]:
        if n["type"] == "room" and n.get("geometry"):
            sp = next((s for s in model["spaces"] if s["id"] == n["id"]), None)
            x, y = px(sp["x"], sp["y"]) if sp else at(n)
            t = n["name"]
            tw = dr.textlength(t, font=font(22))
            dr.rounded_rectangle([x - tw / 2 - 10, y - 18, x + tw / 2 + 10, y + 18], 8, fill=(22, 33, 58, 235))
            dr.text((x - tw / 2, y - 15), t, font=font(22), fill=(255, 255, 255))
    # 문
    dcol = {"open": (21, 128, 61), "closed": (185, 28, 28), "ajar": (180, 83, 9)}
    for n in graph["nodes"]:
        if n["type"] != "door":
            continue
        x, y = at(n)
        c = dcol[n["state"]["door"]]
        dr.rectangle([x - 9, y - 9, x + 9, y + 9], fill=c + (255,), outline=(255, 255, 255), width=2)
        label = n["id"]
        up = n["geometry"]["center"][0] < 2.4                 # 서쪽 벽의 문은 글자를 위에, 동쪽 벽의 문은 아래에 적는다
        dr.text((x - dr.textlength(label, font=font(14)) / 2, y - 32 if up else y + 13), label, font=font(14), fill=c)
    # 물체
    for n in graph["nodes"]:
        if n["type"] == "object" and n["semantics"]["class"] == "round_object":
            x, y = at(n)
            dr.text((x + 12, y - 9), n["name"], font=font(14), fill=(40, 110, 75))
    # 지점
    for n in graph["nodes"]:
        if n["type"] != "place":
            continue
        x, y = at(n)
        hand = "load" in n["affordances"]
        dr.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(217, 70, 239, 255) if hand else (29, 78, 216, 255), outline=(255, 255, 255), width=2)
        dr.text((x + 13, y - 24), n["id"], font=font(17), fill=(120, 20, 140) if hand else (29, 78, 216))
    # 로봇
    rb = next(n for n in graph["nodes"] if n["type"] == "agent")
    if rb["geometry"].get("pose"):
        x, y = px(*rb["geometry"]["pose"][:2])
        dr.ellipse([x - 17, y - 17, x + 17, y + 17], outline=(249, 115, 22, 255), width=4)
    # 왼쪽: 위계와 범례
    dr.rectangle([0, 0, side - 14, h], fill=(255, 255, 255, 255))
    dr.line([(side - 14, 0), (side - 14, h)], fill=(217, 222, 233), width=2)
    y = 18
    dr.text((18, y), "3D scene graph", font=font(24), fill=(22, 33, 58))
    y += 34
    dr.text((18, y), graph["title"], font=font(15), fill=(91, 100, 120))
    y += 30
    kids = {}
    for e in graph["edges"]:
        if e["type"] == "part_of":
            kids.setdefault(e["to"], []).append(e["from"])

    def tree(nid, depth):
        nonlocal y
        n = by[nid]
        if n["type"] == "object" and n["semantics"]["class"] in ("unknown_furniture", "wall_protrusion"):
            return
        mark = {"building": "■", "floor": "▣", "room": "□", "door": "▪", "place": "●", "object": "◆", "agent": "★"}[n["type"]]
        extra = ""
        if n["type"] == "door":
            extra = f"  {STATE_KO[n['state']['door']]}"
        elif n["type"] == "place":
            extra = f"  {n['name']}"
        elif n["type"] == "room":
            extra = f"  ({n['semantics']['class']})"
        col = {"door": dcol.get(n.get("state", {}).get("door", ""), (60, 60, 60)), "place": (29, 78, 216)}.get(n["type"], (22, 33, 58))
        dr.text((18 + depth * 20, y), f"{mark} {n['id'] if n['type'] in ('door', 'place') else n['name']}{extra}", font=font(15), fill=col)
        y += 22
        order = {"door": 0, "place": 1, "object": 2, "room": 3}
        ch = sorted(kids.get(nid, []), key=lambda c: (order.get(by[c]["type"], 9), c))
        hidden = [c for c in ch if by[c]["type"] == "object" and by[c]["semantics"]["class"] == "unknown_furniture"]
        for c in ch:
            tree(c, depth + 1)
        if hidden:
            dr.text((18 + (depth + 1) * 20, y), f"◇ 가구로 보이는 것 {len(hidden)}개", font=font(15), fill=(150, 110, 30))
            y += 22

    root = next(n["id"] for n in graph["nodes"] if n["type"] == "building")
    tree(root, 0)
    floor_id = next(n["id"] for n in graph["nodes"] if n["type"] == "floor")
    for n in graph["nodes"]:                                # 문은 층에 달려 있어 방 아래에 안 나온다: 따로 적는다
        pass
    y += 6
    dr.text((18, y), f"★ {rb['name']} (로봇)  at {rb['state']['at']}", font=font(15), fill=(200, 90, 10))
    y += 34
    for text, col in (("● 지점   ● 물건을 싣고 내리는 지점", (29, 78, 216)), ("■ 문: 초록 열림 / 주황 조금 열림 / 빨강 닫힘", (60, 60, 60)),
                      ("━ 실제로 지나간 길   ┅ 라이다로 보기만 한 길", (29, 78, 216)), ("옅은 파란 벽은 가정으로 둔 벽", (110, 140, 180)),
                      ("노란 조각은 지도에 찍힌 가구", (150, 110, 30))):
        dr.text((18, y), text, font=font(14), fill=col)
        y += 22
    c = graph["counts"]
    y += 8
    dr.text((18, y), "마디 " + ", ".join(f"{k} {v}" for k, v in c.items()), font=font(13), fill=(91, 100, 120))
    y += 20
    ne = {}
    for e in graph["edges"]:
        ne[e["type"]] = ne.get(e["type"], 0) + 1
    dr.text((18, y), "선 " + ", ".join(f"{k} {v}" for k, v in ne.items()), font=font(13), fill=(91, 100, 120))
    img.save(str(path))


def build(site_dir, site=None, model=None):
    site_dir = Path(site_dir)
    site = site or json.loads((site_dir / "site.json").read_text(encoding="utf-8"))
    model = model or json.loads((site_dir / "model.json").read_text(encoding="utf-8"))
    graph = build_graph(site, model)
    (site_dir / "scene_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=1), encoding="utf-8")
    (site_dir / "scene_graph_llm.json").write_text(json.dumps(llm_view(graph), ensure_ascii=False, indent=1), encoding="utf-8")
    write_usd(site_dir / "scene_graph.usda", graph)
    try:
        draw(site_dir / "scene_graph.png", graph, model)
    except ImportError:
        print("주의: Pillow 가 없어 scene_graph.png 는 그리지 못했다")
    return graph


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = Path(sys.argv[1]) if Path(sys.argv[1]).is_dir() else ROOT / "twin" / "sites" / sys.argv[1]
    g = build(d)
    print("3D scene graph: 마디 " + ", ".join(f"{k} {v}" for k, v in g["counts"].items()))
    for e in g["edges"]:
        if e["type"] == "reachable":
            print(f"  길 {e['from']} - {e['to']}: {e['distance_m']} m" + (f", {e['via']} 을 지남" if e["via"] else "") +
                  f", 가장 좁은 여유 {e['min_clearance_m']} m, {'실제로 지나간 길' if e['verified'] == 'driven' else '라이다로 보기만 한 길'}")
    home = next((n["state"]["at"] for n in g["nodes"] if n["type"] == "agent"), None)
    for n in g["nodes"]:
        if n["type"] == "place" and n["semantics"]["role"] == "delivery" and home:
            sp = shortest_path(g, home, n["id"])
            if sp:
                print(f"  {home} → {n['id']} 가장 짧은 길: {' → '.join(sp[0])}  ({sp[1]} m, 문 {', '.join(sp[2])})")


if __name__ == "__main__":
    main()
