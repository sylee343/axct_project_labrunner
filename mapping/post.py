#!/usr/bin/env python3
"""지도와 주행 기록에서 결과물을 만든다 (ROS 불필요: numpy, cv2). 실행은 build_map.sh 가 한다.

    python post.py <작업 폴더> <결과 폴더>

하는 일
  1. 다 만들어진 지도 위에서 라이다 그림을 하나씩 다시 맞춰, 주행 내내의 로봇 자세(경로)를 구한다.
     지도 프로그램이 주행 도중에 알던 자세는 나중에 지도가 고쳐지기(같은 곳을 다시 지나 맞춰지기) 전의 값이라 그대로 쓰지 않는다.
  2. 버튼 표시를 누른 순간의 자세를 경로에서 읽는다. 문 표시는 그 근처에서 통로가 가장 좁은 곳을 찾아 문의 자리와 폭을 잰다.
  3. 결과 폴더에 남긴다:
       map.pgm, map.yaml   Nav2 가 읽는 지도
       path.csv            경로 (시각, x, y, 방향, 맞춤 점수)
       tags.json           표시 (종류, 자리, 방향, 문이면 폭)
       preview.png         지도 위에 경로와 표시를 그린 그림
       summary.json        요약 (크기, 거리, 점수, 주의할 점)
좌표는 모두 지도 좌표(m)다. 원점은 출발할 때의 로봇 자리, x 는 출발할 때 로봇이 보던 쪽, y 는 그 왼쪽이다.

같은 문을 갈 때와 올 때 두 번 표시하면 하나로 합친다(0.6 m 안). 같은 자리에서 다시 누른 지점 표시도 하나로 합친다(0.3 m 안).

결과 폴더에 labels.json 을 두면 그림의 방향과 표시의 이름을 정할 수 있다 (없어도 된다. 다시 만들어도 지워지지 않는다).
    {"rotate_deg": 180, "names": {"P1": "1015", "P2": "1014"}}
  rotate_deg  그림을 반시계 방향으로 돌리는 각도. 90 의 배수. 지도 좌표와 map.pgm 은 그대로이고 preview.png 만 돈다.
  names       표시 번호에 붙이는 이름. tags.json 의 name 에 들어가고, 그림에는 번호 옆에 적힌다 (그림에는 영문과 숫자만 그려진다).
"""
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

LIDAR_X = -0.032          # m, 라이다는 로봇 중심(두 바퀴 사이)보다 3.2 cm 뒤에 있다 (2026-11-25 에 3.3 cm 로 잰 값과 맞는다)
OCC = 65                  # 이 값 이상이면 막힌 칸
UP = 2                    # 거리 지도를 만들 때 지도를 이만큼 잘게 나눈다
SIGMA = 0.06              # m, 라이다 점이 벽에서 이만큼 벗어나면 점수가 0.6 배로 떨어진다
LAM_T, LAM_R = 8.0, 7.0   # 주행 기록으로 예상한 자세에서 벗어나는 것에 주는 벌점 (m^-2, rad^-2)
MERGE_DOOR = 0.6          # m, 이 안에서 다시 누른 문 표시는 같은 문이다
MERGE_PLACE = 0.3         # m, 이 안에서 다시 누른 지점 표시는 같은 지점이다
KIND_KO = {"door": "문", "place": "지점", "object": "물체"}
KIND_ABBR = {"door": "D", "place": "P", "object": "O"}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Field:
    """지도에서 가장 가까운 벽까지의 거리를 미리 계산해 둔 것."""

    def __init__(self, grid, res, origin):
        self.grid, self.res, self.origin = grid, float(res), np.asarray(origin, dtype=float)
        occ = np.kron((grid >= OCC).astype(np.uint8), np.ones((UP, UP), np.uint8))
        self.cell = self.res / UP
        self.dist = (cv2.distanceTransform(1 - occ, cv2.DIST_L2, 5) * self.cell).astype(np.float32)
        self.h, self.w = self.dist.shape
        self.n_occ = int((grid >= OCC).sum())

    def lookup(self, wx, wy):
        c = np.floor((wx - self.origin[0]) / self.cell).astype(np.int64)
        r = np.floor((wy - self.origin[1]) / self.cell).astype(np.int64)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        d = np.full(wx.shape, 1.0, dtype=np.float32)
        d[ok] = self.dist[r[ok], c[ok]]
        return d

    def score(self, pts, poses):
        """poses (C,3) 각각에 대해 라이다 점 pts (K,2) 가 벽에 얼마나 잘 얹히는지 (0~1)."""
        c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
        wx = poses[:, 0][:, None] + c * pts[None, :, 0] - s * pts[None, :, 1]
        wy = poses[:, 1][:, None] + s * pts[None, :, 0] + c * pts[None, :, 1]
        return np.exp(-0.5 * (self.lookup(wx, wy) / SIGMA) ** 2).mean(axis=1)

    def value(self, x, y):
        """지도 칸의 값. 지도 밖은 -1(모름)."""
        c = int(math.floor((x - self.origin[0]) / self.res))
        r = int(math.floor((y - self.origin[1]) / self.res))
        if 0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]:
            return int(self.grid[r, c])
        return -1


def scan_points(r, step=2):
    """라이다 한 장(360칸)을 로봇 중심 좌표의 점들로."""
    idx = np.arange(0, len(r), step)
    rr = r[idx]
    ok = (rr > 0.12) & (rr < 8.0)
    a = np.radians(idx[ok].astype(float) * (360.0 / len(r)))
    return np.c_[rr[ok] * np.cos(a) + LIDAR_X, rr[ok] * np.sin(a)]


def refine(field, pts, seed, pred, lin, ang):
    """seed 둘레를 두 단계 격자로 훑어 가장 잘 맞는 자세를 찾는다. pred 에서 멀어지면 벌점을 준다. (자세, 벌점 뺀 점수)"""
    best = np.array(seed, dtype=float)
    for half_l, step_l, half_a, step_a in ((lin, lin / 4, ang, ang / 4), (lin / 5, lin / 10, ang / 5, ang / 10)):
        dl = np.arange(-half_l, half_l + 1e-9, step_l)
        da = np.arange(-half_a, half_a + 1e-9, step_a)
        gx, gy, ga = np.meshgrid(dl, dl, da, indexing="ij")
        cand = np.c_[best[0] + gx.ravel(), best[1] + gy.ravel(), best[2] + ga.ravel()]
        raw = field.score(pts, cand)
        pen = LAM_T * ((cand[:, 0] - pred[0]) ** 2 + (cand[:, 1] - pred[1]) ** 2) + LAM_R * wrap(cand[:, 2] - pred[2]) ** 2
        k = int(np.argmax(raw - pen))
        best = cand[k]
    return best, float(raw[k])


def compose(p, d):
    """자세 p 에서, 로봇 기준으로 d 만큼 움직인 자세."""
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], p[2] + d[2]])


def between(a, b):
    """자세 a 에서 b 로 가는 움직임을 a 의 로봇 기준으로."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def localize(field, st, sr, odom, slam):
    """모든 라이다 그림의 자세를 차례로 구한다. 주행 기록으로 다음 자세를 예상하고 지도에 맞춰 고친다."""
    ot = odom[:, 0]
    oyaw = np.unwrap(odom[:, 3])
    od = np.c_[np.interp(st, ot, odom[:, 1]), np.interp(st, ot, odom[:, 2]), np.interp(st, ot, oyaw)]
    have = len(slam) > 0
    if have:
        syaw = np.unwrap(slam[:, 3])
        sl = np.c_[np.interp(st, slam[:, 0], slam[:, 1]), np.interp(st, slam[:, 0], slam[:, 2]), np.interp(st, slam[:, 0], syaw)]
    path = np.zeros((len(st), 4))
    cur, switched = None, 0
    for k in range(len(st)):
        pts = scan_points(sr[k])
        if len(pts) < 20:
            path[k] = (*(cur if cur is not None else (sl[k] if have else od[k])), 0.0)
            continue
        if cur is None:
            seed = sl[k] if have else od[k]
            cur, sc = refine(field, pts, seed, seed, 0.30, math.radians(10))
        else:
            step = between(od[k - 1], od[k])
            if math.hypot(step[0], step[1]) < 0.0015 and abs(step[2]) < 0.002:
                path[k] = (cur[0], cur[1], cur[2], path[k - 1, 3])       # 멈춰 있다: 다시 맞추면 격자 간격만큼 떨릴 뿐이다
                continue
            pred = compose(cur, step)
            cur, sc = refine(field, pts, pred, pred, 0.10, math.radians(4))
            # 예상에서 출발한 결과가 나쁘면, 지도 프로그램이 그때 알던 자세에서도 출발해 보고 더 나은 쪽을 쓴다
            if have and sc < 0.35 and (math.hypot(*(sl[k][:2] - cur[:2])) > 0.10 or abs(wrap(sl[k][2] - cur[2])) > 0.08):
                alt, sc2 = refine(field, pts, sl[k], sl[k], 0.20, math.radians(8))
                if sc2 > sc + 0.10:
                    cur, sc, switched = alt, sc2, switched + 1
        path[k] = (cur[0], cur[1], cur[2], sc)
    path[:, 2] = np.unwrap(path[:, 2])
    return path, switched


def path_length(path, hop=0.05):
    """경로의 길이. 맞춤의 잔떨림이 더해지지 않도록 hop 넘게 움직였을 때만 더한다."""
    total, ax, ay = 0.0, path[0, 0], path[0, 1]
    for x, y in path[1:, :2]:
        d = math.hypot(x - ax, y - ay)
        if d >= hop:
            total, ax, ay = total + d, x, y
    return total + math.hypot(path[-1, 0] - ax, path[-1, 1] - ay)


def pose_at(st, path, t):
    return np.array([np.interp(t, st, path[:, 0]), np.interp(t, st, path[:, 1]), np.interp(t, st, path[:, 2])])


def ray(field, x, y, th, limit=1.6):
    """(x, y) 에서 th 방향으로 가다 처음 만나는 벽까지의 거리. 못 만나면 None."""
    for d in np.arange(0.0, limit, 0.01):
        if field.value(x + d * math.cos(th), y + d * math.sin(th)) >= OCC:
            return float(d)
    return None


def door_at(field, st, path, t):
    """표시한 곳 앞뒤 0.6 m 의 경로에서 좌우 벽 사이가 가장 좁은 곳을 문으로 본다. (중심 x, y, 지나간 방향, 폭) 또는 None."""
    k0 = int(np.argmin(np.abs(st - t)))
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))]
    near = np.where(np.abs(arc - arc[k0]) <= 0.6)[0]
    best = None
    for k in near[:: max(1, len(near) // 60)]:
        x, y = path[k, 0], path[k, 1]
        a, b = path[max(k - 5, 0)], path[min(k + 5, len(path) - 1)]
        th = math.atan2(b[1] - a[1], b[0] - a[0]) if math.hypot(b[0] - a[0], b[1] - a[1]) > 0.03 else path[k, 2]
        left, right = ray(field, x, y, th + math.pi / 2), ray(field, x, y, th - math.pi / 2)
        if left is None or right is None:
            continue
        width = left + right
        if best is None or width < best[3]:
            off = (left - right) / 2
            best = (x + off * math.cos(th + math.pi / 2), y + off * math.sin(th + math.pi / 2), th, width)
    return best


def write_map(grid, res, origin, out):
    img = np.full(grid.shape, 205, np.uint8)
    img[(grid >= 0) & (grid < OCC)] = 254
    img[grid >= OCC] = 0
    cv2.imwrite(str(out / "map.pgm"), np.flipud(img))
    (out / "map.yaml").write_text(
        f"image: map.pgm\nmode: trinary\nresolution: {res:.4f}\norigin: [{origin[0]:.4f}, {origin[1]:.4f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


def load_labels(out):
    """결과 폴더의 labels.json 을 읽는다. (그림을 돌리는 각도, {표시 번호: 이름}). 없거나 잘못됐으면 (0, {})."""
    f = out / "labels.json"
    if not f.exists():
        return 0, {}
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        rot = int(d.get("rotate_deg", 0))
        names = {str(k): str(v) for k, v in dict(d.get("names", {})).items()}
    except (ValueError, TypeError, AttributeError) as e:
        print(f"주의: labels.json 을 읽지 못했습니다 ({e}). 이름과 회전 없이 그립니다.")
        return 0, {}
    if rot % 90:
        print(f"주의: labels.json 의 rotate_deg 는 90 의 배수만 됩니다 ({rot}). 돌리지 않고 그립니다.")
        rot = 0
    return rot % 360, names


def draw_preview(grid, res, origin, path, tags, out, rot=0):
    h, w = grid.shape
    s = int(max(2, min(8, 2600 // max(h, w))))
    img = np.full((h, w, 3), 205, np.uint8)
    img[(grid >= 0) & (grid < OCC)] = 255
    img[grid >= OCC] = 0
    img = cv2.resize(np.flipud(img), (w * s, h * s), interpolation=cv2.INTER_NEAREST)
    k, bw, bh = (rot // 90) % 4, w * s, h * s          # 돌리기 전 그림의 크기
    img = np.ascontiguousarray(np.rot90(img, k))
    ih = img.shape[0]
    pad = 46
    img = cv2.copyMakeBorder(img, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    def px(x, y):
        u, v = (x - origin[0]) / res * s, (h - (y - origin[1]) / res) * s
        if k == 1:
            u, v = v, bw - u
        elif k == 2:
            u, v = bw - u, bh - v
        elif k == 3:
            u, v = bh - v, u
        return int(round(u)), int(round(v))

    busy = (img[:, :, 0] < 100).astype(np.uint8)          # 글자를 놓을 때 피할 곳: 벽, 경로, 표시, 먼저 놓은 글자
    pts = np.array([px(x, y) for x, y in path[::3, :2]], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (200, 90, 0), max(1, s // 3), cv2.LINE_AA)
        cv2.polylines(busy, [pts], False, 1, s)
    for p, color in ((px(*path[0, :2]), (0, 160, 0)), (px(*path[-1, :2]), (0, 0, 220))):
        cv2.circle(img, p, s + 3, color, -1, cv2.LINE_AA)
        cv2.circle(busy, p, s + 5, 1, -1)
    fs, th = max(0.45, s * 0.11), max(1, s // 4)
    colors = {"door": (0, 110, 230), "place": (190, 0, 190), "object": (170, 150, 0)}
    for t in tags:
        p = px(t["x"], t["y"])
        if t["kind"] == "door" and t.get("width_m"):
            n = t["yaw"] + math.pi / 2
            hw = t["width_m"] / 2
            a = px(t["x"] + hw * math.cos(n), t["y"] + hw * math.sin(n))
            b = px(t["x"] - hw * math.cos(n), t["y"] - hw * math.sin(n))
            cv2.line(img, a, b, (0, 140, 255), max(2, s // 2), cv2.LINE_AA)
            cv2.line(busy, a, b, 1, s)
        cv2.circle(img, p, s + 1, colors[t["kind"]], -1, cv2.LINE_AA)
        cv2.circle(busy, p, s + 3, 1, -1)
    for t in tags:                                        # 글자는 표시 둘레에서 가장 덜 가리는 자리에 놓는다
        p = px(t["x"], t["y"])
        name = t.get("name", "")
        text = t["id"] + (f" {name}" if name and name.isascii() else "")     # 이 글꼴은 영문과 숫자만 그린다
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        g, best = s + 4, None
        for dx, dy in ((g, -g), (g, g + tht), (-g - tw, -g), (-g - tw, g + tht), (-tw // 2, -2 * g), (-tw // 2, 2 * g + tht)):
            x0, y0 = p[0] + dx, p[1] + dy                 # 글자의 왼쪽 아래 구석
            if x0 < 3 or y0 - tht < 3 or x0 + tw > img.shape[1] - 3 or y0 + base > ih - 3:
                continue
            cost = int(busy[y0 - tht - 3: y0 + base + 3, x0 - 3: x0 + tw + 3].sum())
            if best is None or cost < best[0]:
                best = (cost, x0, y0)
        _, x0, y0 = best if best is not None else (0, p[0] + g, p[1] - g)
        cv2.putText(img, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 2, cv2.LINE_AA)
        cv2.putText(img, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, colors[t["kind"]], th, cv2.LINE_AA)
        busy[max(0, y0 - tht - 3): y0 + base + 3, max(0, x0 - 3): x0 + tw + 3] = 1
    y0 = ih + 30
    bar = int(round(1.0 / res * s))
    cv2.line(img, (12, y0), (12 + bar, y0), (0, 0, 0), 3)
    cv2.putText(img, "1 m", (18 + bar, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    legend = "green start, red end, blue path | D door, P place, O object" + (f" | view turned {rot} deg" if rot else "")
    cv2.putText(img, legend, (90 + bar, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "preview.png"), img)


def main():
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    g = np.load(work / "slam" / "grid.npz")
    grid, res, origin = g["grid"], float(g["resolution"]), g["origin"]
    sc = np.load(work / "scans.npz")
    st, sr = sc["t"], sc["r"]
    odom = np.load(work / "odom.npz")["odom"]
    slam = np.loadtxt(work / "slam" / "slam_poses.csv", delimiter=",", skiprows=1, ndmin=2)
    drive = json.loads((work / "drive.json").read_text(encoding="utf-8"))
    slam_info = json.loads((work / "slam" / "slam_info.json").read_text())

    field = Field(grid, res, origin)
    if field.n_occ < 20:
        sys.exit("지도에 벽이 거의 없습니다. 기록을 확인하세요.")
    path, switched = localize(field, st, sr, odom, slam)
    with open(out / "path.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t", "x", "y", "yaw", "score"])
        for t, p in zip(st, path):
            wr.writerow([f"{t:.3f}", f"{p[0]:.3f}", f"{p[1]:.3f}", f"{p[2]:.4f}", f"{p[3]:.3f}"])

    tags, count = [], {}
    for ev in drive["tags"]["final"]:
        kind = ev["kind"]
        if kind not in KIND_KO:
            continue
        t = float(ev["stamp"])
        p = pose_at(st, path, min(max(t, st[0]), st[-1]))
        tag = {"kind": kind, "t": round(t, 3), "x": round(float(p[0]), 3), "y": round(float(p[1]), 3),
               "yaw": round(float(wrap(p[2])), 4), "pressed_at": [[round(float(p[0]), 3), round(float(p[1]), 3)]],
               "in_recording": bool(st[0] <= t <= st[-1])}
        if kind == "door":
            d = door_at(field, st, path, t)
            if d is not None and 0.5 <= d[3] <= 1.6:
                tag.update(x=round(d[0], 3), y=round(d[1], 3), yaw=round(float(wrap(d[2])), 4), width_m=round(d[3], 2))
            else:
                tag["width_m"] = None        # 근처에서 양쪽 벽을 찾지 못했다. 자리는 누른 순간의 로봇 자리다
            same = next((o for o in tags if o["kind"] == "door" and math.hypot(o["x"] - tag["x"], o["y"] - tag["y"]) < MERGE_DOOR), None)
            if same is not None:             # 같은 문을 갈 때와 올 때 두 번 표시했다: 하나로 합친다
                n = len(same["pressed_at"])
                same["x"] = round((same["x"] * n + tag["x"]) / (n + 1), 3)
                same["y"] = round((same["y"] * n + tag["y"]) / (n + 1), 3)
                widths = [w for w in (same.get("width_m"), tag.get("width_m")) if w]
                same["width_m"] = round(sum(widths) / len(widths), 2) if widths else None
                same["pressed_at"] += tag["pressed_at"]
                continue
        elif kind == "place":
            same = next((o for o in tags if o["kind"] == "place" and math.hypot(o["x"] - tag["x"], o["y"] - tag["y"]) < MERGE_PLACE), None)
            if same is not None:             # 같은 자리에서 다시 눌렀다(도착해서 한 번, 돌아서서 한 번 등): 하나로 합친다. 방향은 처음 것
                n = len(same["pressed_at"])
                same["x"] = round((same["x"] * n + tag["x"]) / (n + 1), 3)
                same["y"] = round((same["y"] * n + tag["y"]) / (n + 1), 3)
                same["pressed_at"] += tag["pressed_at"]
                continue
        count[kind] = count.get(kind, 0) + 1
        tag = {"id": f"{KIND_ABBR[kind]}{count[kind]}", "label": f"{KIND_KO[kind]} {count[kind]}", **tag}
        tags.append(tag)
    rot, names = load_labels(out)
    for tag in tags:
        if tag["id"] in names:
            tag["name"] = names[tag["id"]]
    unknown = sorted(set(names) - {t["id"] for t in tags})
    if unknown:
        print(f"주의: labels.json 에 이번 지도에 없는 표시 번호가 있습니다: {', '.join(unknown)}")
    (out / "tags.json").write_text(json.dumps(tags, ensure_ascii=False, indent=1), encoding="utf-8")

    write_map(grid, res, origin, out)
    draw_preview(grid, res, origin, path, tags, out, rot)

    known = grid >= 0
    rows, cols = np.where(known)
    scores = path[:, 3]
    end_gap = float(math.hypot(path[-1, 0] - path[0, 0], path[-1, 1] - path[0, 1]))
    notes = []
    if slam_info.get("dropped_scans"):
        notes.append(f"지도 프로그램이 라이다 그림 {slam_info['dropped_scans']}장을 버렸다")
    if slam_info.get("queue_warnings"):
        notes.append(f"지도 프로그램이 밀렸다는 경고 {slam_info['queue_warnings']}번 (더 느린 속도로 다시 만들어 본다: --rate 1)")
    if float(np.mean(scores < 0.3)) > 0.10:
        notes.append(f"지도와 잘 맞지 않는 구간이 {np.mean(scores < 0.3) * 100:.0f} % 다 (사람이 많이 움직였거나 지도가 어긋났을 수 있다)")
    if any(t["kind"] == "door" and t.get("width_m") is None for t in tags):
        notes.append("폭을 재지 못한 문 표시가 있다 (문틀을 지나는 순간에 누르지 않았거나, 문 옆 벽이 지도에 없다)")
    if drive["scan"]["gaps_over_0.5s"] or drive["odom"]["gaps_over_0.5s"]:
        notes.append("기록이 0.5초 넘게 끊긴 곳이 있다")
    summary = {
        "map": {"resolution_m": res, "cells": [int(grid.shape[1]), int(grid.shape[0])],
                "known_area_m": [round(float((cols.max() - cols.min() + 1) * res), 2), round(float((rows.max() - rows.min() + 1) * res), 2)]
                if len(rows) else [0, 0],
                "free_m2": round(float(((grid >= 0) & (grid < OCC)).sum() * res * res), 1), "wall_cells": field.n_occ},
        "drive": {"duration_s": drive["duration_s"], "path_m": round(path_length(path), 2), "odom_path_m": drive["odom"]["path_m"],
                  "start_to_end_m": round(end_gap, 2), "battery_v": drive.get("battery_v")},
        "fit": {"score_median": round(float(np.median(scores)), 3), "score_p10": round(float(np.percentile(scores, 10)), 3),
                "below_0.3_fraction": round(float(np.mean(scores < 0.3)), 3), "reseeded_from_slam": switched},
        "tags": {k: sum(1 for t in tags if t["kind"] == k) for k in KIND_KO},
        "doors": [{"id": t["id"], "width_m": t.get("width_m")} for t in tags if t["kind"] == "door"],
        "preview": {"rotate_deg": rot},
        "slam": slam_info, "notes": notes,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    m, d, fit = summary["map"], summary["drive"], summary["fit"]
    print(f"지도: 알아낸 범위 {m['known_area_m'][0]} x {m['known_area_m'][1]} m, 빈 곳 {m['free_m2']} m^2, 한 칸 {res * 100:.0f} cm")
    print(f"경로: {d['path_m']} m (바퀴 기록으로는 {d['odom_path_m']} m), 출발점과 끝점 사이 {d['start_to_end_m']} m")
    print(f"지도와 맞는 정도: 중앙값 {fit['score_median']}, 아래 10 % {fit['score_p10']} (1 에 가까울수록 좋다. 0.3 아래인 그림 {fit['below_0.3_fraction'] * 100:.0f} %)")
    print("표시: " + (", ".join(f"{t['id']}({t.get('name') or t['label']}" + (f", 폭 {t['width_m']} m" if t.get("width_m") else "")
                                + (f", {len(t['pressed_at'])}번 누름" if len(t["pressed_at"]) > 1 else "") + ")" for t in tags) or "없음"))
    if rot:
        print(f"그림은 반시계 방향으로 {rot}도 돌려 그렸습니다 (labels.json). 지도 좌표는 그대로입니다.")
    for n in notes:
        print(f"주의: {n}")
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
