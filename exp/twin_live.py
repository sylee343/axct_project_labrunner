#!/usr/bin/env python3
"""주행하며 고쳐 가는 scene graph (살아 있는 트윈). 본 것을 넣고, 지나간 뒤 정리하고, 없어진 것을 지우고, 파일로 남긴다.

    twin = LiveTwin("corridor_1")                      지도에서 만든 scene graph 로 시작한다
    cand = twin.candidate(U, V, 로봇 자리, 물체, smap, 로봇에 필요한 폭)      본 물체를 넣은 scene graph 를 만들어 본다 (아직 넣지 않는다)
    twin.commit(cand, now)                             넣는다: 물체 obs_k, 막힌 길, 로봇의 임시 지점 R_k, 양옆 우회 지점 B_k_*
    twin.mark_driven(route)                            로봇이 실제로 지나간 우회로를 '지나감'으로 적는다
    twin.settle(now)                                   물체를 지나간 뒤: 로봇의 임시 지점을 지우고, 물체를 '전에 본 물체'로 남긴다
    twin.gone(oid, now)                                그 자리가 비어 있는 것을 보았다: 물체와 우회 지점을 지우고 막힌 길을 다시 연다
    twin.save(path) / LiveTwin.load(path)              다음 심부름이 이어 쓴다

scene graph 가 바뀔 때마다 version 이 오른다. 실행기(exp/executor.py)는 계획을 세운 뒤 version 이 올랐으면 남은 일을 다시 추론한다.
memory=False 면 지나간 뒤 모두 잊는다 (견주기 위한 조건: 트윈을 갱신하지 않는 로봇).
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import world  # noqa: E402
from world import scene_graph  # noqa: E402


def ago(seconds):
    if seconds < 90:
        return "방금"
    if seconds < 5400:
        return f"{round(seconds / 60)}분 전"
    return f"{round(seconds / 3600)}시간 전"


class LiveTwin:
    def __init__(self, site="corridor_1", overlay=None, memory=True):
        self.site, self.memory = site, memory
        self.base = scene_graph.load(site)
        self.overlay = overlay
        if overlay:                                         # 실험용 덧붙임: 지점과 길을 더한다 (exp/overlay_*.json)
            apply_overlay(self.base, overlay)
        self.graph = copy.deepcopy(self.base)
        self.geo = world.base_geometry(self.graph)
        self.version, self.k = 0, 0
        self.things = {}             # 지도에 없던 물체: id → {xy, width, edge, m_from_u, where, sides, moving, first_seen, last_seen, seen_n, settled}
        self.sights, self.s = {}, 0  # 길을 막지 않는 '본 물체': id → {xy, size, first_seen, last_seen, seen_n}. 길과 계획에는 영향이 없다 (scene graph 의 길은 그대로)
        self.history = []            # 고친 기록

    # ── 고치기 ──
    def _log(self, now, kind, text, **more):
        self.version += 1
        self.history.append(dict(more, t=round(now, 1), version=self.version, kind=kind, text=text))

    def _note(self, now, kind, text, **more):
        """판 번호를 올리지 않는 기록: 길이 바뀌지 않는 일 (본 물체를 적거나 지울 때). 다시 계획하게 만들지 않는다."""
        self.history.append(dict(more, t=round(now, 1), version=self.version, kind=kind, text=text))

    def sight(self, xy, size, now):
        """길을 막지 않는 물체를 보았다. 전에 적은 것과 가까우면(0.6 m) 그것을 고치고, 아니면 새로 적는다. (id, 새로 적었는가)"""
        for oid, o in self.sights.items():
            if math.hypot(xy[0] - o["xy"][0], xy[1] - o["xy"][1]) < 0.6:
                if now - o["last_seen"] >= 1.0:
                    o["last_seen"], o["seen_n"] = now, o["seen_n"] + 1
                if size[0] * size[1] > o["size"][0] * o["size"][1]:      # 더 넓게 보였을 때의 자리와 크기를 남긴다 (한쪽만 보이면 작게 보인다)
                    o["xy"], o["size"] = list(xy), list(size)
                return oid, False
        self.s += 1
        oid = f"seen_{self.s}"
        self.sights[oid] = {"xy": list(xy), "size": list(size), "first_seen": now, "last_seen": now, "seen_n": 1}
        self._note(now, "sighted", f"길 옆에서 지도에 없는 물체 {oid} 를 보았다 (자리 ({xy[0]:.2f}, {xy[1]:.2f}), 보인 크기 {size[0]:.2f} × {size[1]:.2f} m). 길을 막지 않아 길은 그대로 둔다.", obstacle=oid)
        return oid, True

    def unsight(self, oid, now):
        if self.sights.pop(oid, None) is not None:
            self._note(now, "sight_gone", f"{oid} 가 있던 자리가 비어 있는 것을 라이다로 보았다. 본 물체에서 지웠다.", obstacle=oid)
            return True
        return False

    def candidate(self, u_id, v_id, robot_xy, track, smap, needs_width):
        """본 물체를 넣은 scene graph 를 만들어 본다. (새 graph, 새 geo, 요약)"""
        return world.add_event(self.graph, self.geo, self.k + 1, u_id, v_id, robot_xy, track, smap, needs_width)

    def commit(self, cand, now):
        g2, geo2, s = cand
        self.graph, self.geo, self.k = copy.deepcopy(g2), (dict(geo2[0]), dict(geo2[1])), s["k"]      # cand 는 기록에도 남는다: 따로 떼어 둔다
        self.things[s["obstacle"]] = {"xy": s["xy"], "width": s["width"], "depth": s["depth"], "edge": s["edge"], "m_from_u": s["m_from_u"], "where": s["where"],
                                      "sides": s["sides"], "moving": s["moving"], "robot_place": s["robot_place"],
                                      "first_seen": now, "last_seen": now, "seen_n": 1, "settled": False}
        for oid in [o for o, v in self.sights.items() if math.hypot(v["xy"][0] - s["xy"][0], v["xy"][1] - s["xy"][1]) < 0.6 + max(s["width"], s["depth"]) / 2]:
            del self.sights[oid]                            # 길 옆에서 본 것으로 적어 둔 물체가 이제 길을 막는다: 막는 물체로 옮겨 적는다
        sides = ", ".join(f"{x['a']}-{x['b']}(폭 {x['width']} m)" for x in s["sides"]) or "없음"
        u, v = s["edge"]
        self._log(now, "added", f"{u} 에서 {v} 로 가는 길에서 지도에 없는 물체 {s['obstacle']} 를 보았다 ({u} 에서 {s['m_from_u']:.1f} m, 폭 {s['width']} m"
                                + (", 움직임" if s["moving"] else "") + f"). 그 길을 막힌 것으로 적고 우회 지점을 넣었다: {sides}.", obstacle=s["obstacle"])

    def mark_driven(self, route):
        for a, b in zip(route, route[1:]):
            for e in self.graph["edges"]:
                if e["type"] == "reachable" and e.get("temporary") and {e["from"], e["to"]} == {a, b} and e["verified"] != "driven":
                    e["verified"] = "driven"
                    for t in self.things.values():
                        for sd in t["sides"]:
                            if {a, b} == {sd["a"], sd["b"]}:
                                t["used"] = sd["side"]

    def _drop(self, ids):
        self.graph["nodes"] = [n for n in self.graph["nodes"] if n["id"] not in ids]
        self.graph["edges"] = [e for e in self.graph["edges"] if e.get("from") not in ids and e.get("to") not in ids]
        places, edges = self.geo
        self.geo = ({k: v for k, v in places.items() if k not in ids}, {k: v for k, v in edges.items() if k[0] not in ids and k[1] not in ids})

    def settle(self, now):
        """물체를 지나간 뒤(또는 심부름이 끝난 뒤)의 정리. 바뀐 것이 있으면 참."""
        fresh = [oid for oid, t in self.things.items() if not t["settled"]]
        robot_places = {n["id"] for n in self.graph["nodes"] if n.get("temporary") == "robot_position"}
        if not fresh and not robot_places:
            return False
        if not self.memory:
            self.forget(now)
            return True
        self._drop(robot_places)
        for oid in fresh:
            t = self.things[oid]
            if t["moving"]:                                 # 움직이던 물체는 지나가고 없다: 남기지 않는다
                self._remove(oid)
                self._log(now, "passed", f"움직이던 물체 {oid} 는 지나갔다. 막혔던 길을 다시 열고 우회 지점을 지웠다.", obstacle=oid)
                continue
            t["settled"] = True
            node = scene_graph.node(self.graph, oid)
            u = t["edge"][0]
            node["name"] = "전에 본 물체 (지도에 없음)"
            node["observed"] = {"by": "lidar", "on_path": "-".join(t["edge"]), f"m_from_{u}": t["m_from_u"], "width_m": t["width"], "position": t["where"]}
            m = t.get("measured")
            if m:                                           # 지나가며 잰 크기 (measure)
                if m.get("depth") is not None:
                    node["observed"]["depth_m"] = t["depth"]
                node["observed"]["size_from"] = "지나가며 여러 쪽에서 잼" if m.get("depth") is not None else "앞면만 봄 (깊이는 모름)"
            used = t.get("used")
            lane = next(("-".join((sd["a"], sd["b"])) for sd in t["sides"] if sd["side"] == used), None)
            self._log(now, "settled", f"{oid} 를 scene graph 에 남겼다 ({'-'.join(t['edge'])} 길은 막힘"
                                      + (f", 로봇은 우회로 {lane} 로 지나왔다" if lane else ", 지나가지 못했다") + ").", obstacle=oid)
        return True

    def measure(self, oid, fp, now):
        """지나가며 여러 자리에서 본 점으로 잰 크기(world.footprint)를 적는다. 적은 것이 있으면 참.
        처음 볼 때는 앞면의 폭만 재고 깊이는 폭만큼으로 가정한다. 옆과 뒤를 본 뒤에는 잰 값으로 바꾼다 (깊이를 못 쟀으면 폭과 자리만 고친다)."""
        t = self.things.get(oid)
        if t is None or t.get("moving"):
            return False
        w, d = fp["width"], fp["depth"]
        was = t.get("measured") or {}
        if was and abs(w - t["width"]) < 0.05 and (d is None or (was.get("depth") and abs(d - t["depth"]) < 0.05)):
            return False                                    # 전에 잰 것과 같다
        if was.get("depth") and d is None:
            return False                                    # 전에 깊이까지 쟀는데 이번에는 앞면만 보았다: 그대로 둔다
        w0, d0 = t["width"], t["depth"]
        t.update(width=w, where=fp["where"], m_from_u=fp["m_from_u"], measured={"width": w, "depth": d, "faces": fp["faces"], "points": fp["points"], "first_width": was.get("first_width", w0)})
        if d is not None:
            t.update(depth=d, xy=fp["center"])
        node = scene_graph.node(self.graph, oid)
        if node is not None:
            node["geometry"]["center"] = [t["xy"][0], t["xy"][1], 0.0]
            node["geometry"]["size_m"] = [t["width"], t["depth"]]
            ob = node.setdefault("observed", {})
            ob["width_m"] = t["width"]
            ob["position"] = t["where"]
            if d is not None:
                ob["depth_m"] = d
            ob["size_from"] = "지나가며 여러 쪽에서 잼" if d is not None else "앞면만 봄 (깊이는 모름)"
        self._log(now, "measured", f"{oid} 의 크기를 지나가며 다시 쟀다: 폭 {w:.2f} m" + (f", 깊이 {d:.2f} m" if d is not None else ", 깊이는 보지 못함")
                                   + f" (처음 본 값은 폭 {w0:.2f} m, 깊이는 {d0:.2f} m 로 가정).", obstacle=oid)
        return True

    def _remove(self, oid):
        t = self.things.pop(oid)
        for e in self.graph["edges"]:
            if e.get("blocked_by") == oid:
                del e["blocked_by"]
        used_elsewhere = {p for o in self.things.values() for p in o["edge"]}
        ids = {oid} | {p for sd in t["sides"] for p in (sd["a"], sd["b"]) if p not in used_elsewhere}
        self._drop(ids)

    def gone(self, oid, now):
        """그 물체를 지운다. 지운 물체의 기록을 돌려준다 (없던 것이면 None)."""
        if oid not in self.things:
            return None
        t = self.things[oid]
        edge = "-".join(t["edge"])
        self._remove(oid)
        self._log(now, "gone", f"{oid} 가 있던 자리가 비어 있는 것을 라이다로 보았다. 막혔던 길 {edge} 를 다시 열고 우회 지점을 지웠다.", obstacle=oid)
        return t

    def locate_robot(self, xy, edge, now):
        """로봇이 지점이 아닌 곳에 서 있을 때(가던 우회로가 scene graph 에서 지워졌을 때): 그 자리에 임시 지점을 만들어 edge 의 두 끝과 잇는다."""
        self.k += 1
        rid = f"R{self.k}"
        self.graph["nodes"].append({"id": rid, "type": "place", "name": "로봇이 지금 있는 자리 (임시 지점)", "temporary": "robot_position", "between": list(edge),
                                    "semantics": {"class": "place", "role": "robot_position", "room": "corridor"},
                                    "geometry": {"pose": [round(xy[0], 3), round(xy[1], 3), 0.0], "yaw_deg": None}, "state": {},
                                    "affordances": ["goto", "wait"], "uncertainty": {"level": "lidar_now", "note": "주행 중에 만든 임시 지점"}})
        places, edges = self.geo
        places[rid] = (float(xy[0]), float(xy[1]))
        for other in edge:
            poly = [[round(xy[0], 3), round(xy[1], 3)], [round(places[other][0], 3), round(places[other][1], 3)]]
            self.graph["edges"].append({"type": "reachable", "from": rid, "to": other, "via": None, "distance_m": round(world.plen(poly), 2),
                                        "verified": "lidar_now", "wide_enough": True, "waypoints": poly, "temporary": True})
            edges[(rid, other)] = [tuple(q) for q in poly]
        self._log(now, "located", f"로봇은 임시 지점 {rid} 에 서 있다 ({edge[0]} 과 {edge[1]} 사이).")
        return rid

    def seen(self, oid, now):
        t = self.things.get(oid)
        if t and now - t["last_seen"] >= 1.0:
            t["last_seen"], t["seen_n"] = now, t["seen_n"] + 1

    def forget(self, now):
        """본 것을 모두 잊는다 (트윈을 갱신하지 않는 조건)."""
        self.graph = copy.deepcopy(self.base)
        self.geo = world.base_geometry(self.graph)
        self.things, self.sights = {}, {}
        self._log(now, "forgot", "지나간 뒤 본 것을 scene graph 에 남기지 않았다 (트윈을 갱신하지 않는 조건).")

    # ── 읽기 ──
    def remembered(self):
        return [oid for oid, t in self.things.items() if t["settled"]]

    def graph_now(self, now):
        """언어 모델과 검사기에 줄 scene graph: 전에 본 물체에 '본 지 얼마나 됐는지'를 붙인다."""
        g = copy.deepcopy(self.graph)
        for oid, t in self.things.items():
            if t["settled"]:
                scene_graph.node(g, oid)["observed"]["last_seen"] = ago(now - t["last_seen"])
        return g

    def changes_since(self, version):
        return [h["text"] for h in self.history if h["version"] > version and h["kind"] not in ("sighted", "sight_gone")]

    def snapshot(self):
        """그림과 영상에 쓸 요약: 임시 지점과 길, 물체."""
        places = {n["id"]: n["geometry"]["pose"][:2] for n in self.graph["nodes"] if n["type"] == "place" and n.get("temporary")}
        edges = [{"from": e["from"], "to": e["to"], "waypoints": e["waypoints"], "width_m": e.get("width_m"), "blocked_by": e.get("blocked_by"),
                  "verified": e["verified"], "ok": bool(e["wide_enough"] and not e.get("blocked_by"))}
                 for e in self.graph["edges"] if e["type"] == "reachable" and (e.get("temporary") or e.get("blocked_by"))]
        return {"version": self.version, "places": places, "edges": edges,
                "things": {oid: dict({k: t[k] for k in ("xy", "width", "depth", "edge", "settled", "moving")}, measured=bool((t.get("measured") or {}).get("depth")))
                           for oid, t in self.things.items()},
                "sights": {oid: {"xy": list(o["xy"]), "size": list(o["size"])} for oid, o in self.sights.items()}}

    # ── 파일 ──
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"site": self.site, "overlay": self.overlay, "memory": self.memory, "version": self.version, "k": self.k,
                                          "things": self.things, "sights": self.sights, "s": self.s, "history": self.history, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "graph": self.graph},
                                         ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path, memory=True, overlay=None):
        """저장한 트윈을 읽는다. overlay 를 주면 (저장할 때 없었던) 덧붙임을 더한다."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        tw = cls(d["site"], overlay=d.get("overlay") or overlay, memory=memory)
        tw.graph = d["graph"]
        if overlay and not d.get("overlay"):
            apply_overlay(tw.graph, overlay)
        tw.geo = world.base_geometry(tw.graph)
        tw.version, tw.k, tw.things, tw.history = d["version"], d["k"], d["things"], d["history"]
        tw.sights, tw.s = d.get("sights") or {}, d.get("s") or 0
        return tw


def apply_overlay(graph, overlay):
    """scene graph 에 지점과 길을 덧붙인다. overlay: {"places": [{id, name, room, role, pose}], "paths": [{from, to, waypoints}], "rooms": {id: {name, aliases}}}"""
    for rid, r in (overlay.get("rooms") or {}).items():
        n = scene_graph.node(graph, rid)
        if n is not None:
            n["name"] = r.get("name", n["name"])
            n["semantics"]["aliases"] = list(r.get("aliases", n["semantics"].get("aliases", [])))
    for p in overlay.get("places") or []:
        graph["nodes"].append({"id": p["id"], "type": "place", "name": p["name"],
                               "semantics": {"class": "place", "role": p.get("role", "waypoint"), "room": p.get("room", "corridor")},
                               "geometry": {"pose": [p["pose"][0], p["pose"][1], 0.0], "yaw_deg": None}, "state": {},
                               "affordances": ["goto", "wait"], "uncertainty": {"level": "assumed", "note": p.get("note", "실험용으로 덧붙인 지점")}})
    for e in overlay.get("paths") or []:
        graph["edges"].append({"type": "reachable", "from": e["from"], "to": e["to"], "via": None, "distance_m": round(world.plen(e["waypoints"]), 2),
                               "verified": "observed", "wide_enough": True, "waypoints": e["waypoints"]})
