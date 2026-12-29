"""从 SkillCorner 公开追踪数据导出样课用的真实比赛画面，写到 h5/data/real-scenes.json。

用法：python tools/build_real_scenes.py [--data-dir 已下载数据的目录]
只用标准库。没有本地数据时会自动下载，每场约 90 MB。

每个画面都要过同一条“谁空着”规则（和 h5/lib/rule.ts 一致），而且答案和其他人拉得开：
答案至少富余 0.15，其他人至少差 0.35，不然直接报错。
"""
import argparse
import csv
import json
import math
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "h5", "data", "real-scenes.json")
RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches"
LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches"

# (用途, 视角, 比赛, 定格帧)。人工逐个看过后挑出来的。
PICKS = [
    ("form-a", "top", 2015213, 40729), ("form-a", "top", 1953632, 37337), ("form-a", "top", 2007448, 6173),
    ("form-a", "top", 2006363, 32799), ("form-a", "top", 2007721, 17294),
    ("form-a", "tv", 1874553, 35509), ("form-a", "tv", 2006363, 13697), ("form-a", "tv", 1986691, 27101),
    ("form-a", "tv", 1874553, 13359), ("form-a", "tv", 1996435, 48281),
    ("form-b", "top", 1925299, 40111), ("form-b", "top", 2013725, 21847), ("form-b", "top", 2010085, 45195),
    ("form-b", "top", 2017461, 41472), ("form-b", "top", 2016236, 19077),
    ("form-b", "tv", 1927964, 3595), ("form-b", "tv", 2015213, 57852), ("form-b", "tv", 1959846, 46960),
    ("form-b", "tv", 1996435, 12449), ("form-b", "tv", 2013725, 56506),
    ("practice", "top", 1996435, 14180), ("practice", "top", 1927964, 21308),
    ("practice", "tv", 1996436, 31395), ("practice", "tv", 1986691, 2143),
]

# 各场转播主机位的位置（米，原点在球场中心，y 为负是镜头这一侧，z 是高度）。
# 用公开数据里的镜头范围反推：同一场比赛的所有画面共用一个机位，误差最小的位置。
CAMERAS = {
    1874553: (0.0, -73.5, 20.94), 1925299: (0.19, -68.25, 10.94), 1927964: (0.38, -64.5, 20.31),
    1953632: (0.19, -70.5, 14.38), 1959846: (1.5, -55.5, 9.69), 1986691: (0.38, -64.5, 19.38),
    1996435: (0.19, -72.0, 19.84), 1996436: (0.0, -91.5, 22.5), 2006363: (1.69, -55.5, 10.0),
    2007448: (-0.19, -67.88, 13.75), 2007721: (0.0, -91.5, 19.22), 2010085: (1.31, -54.38, 12.97),
    2013725: (-0.19, -55.5, 8.91), 2015213: (-0.19, -54.38, 10.0), 2016236: (0.19, -55.88, 6.09),
    2017461: (1.5, -55.5, 9.53),
}

STEP, BEFORE, AFTER = 2, 24, 36        # 原始数据 10 帧/秒，隔一帧取一次；定格前 2.4 秒，变式练再放 3.6 秒
HALF_H = 9 / 32                        # 16:9 画面，宽记为 1 时高度的一半
V_BALL, V_RUN, REACT, TIME_MIN, LANE_MIN, AHEAD_MIN = 15.0, 7.0, 0.3, 0.5, 0.1, 8.0
KIND = {"LB": "fullback", "RB": "fullback", "LWB": "fullback", "RWB": "fullback", "LCB": "centreback", "RCB": "centreback",
        "CB": "centreback", "GK": "keeper", "LM": "wide", "RM": "wide", "LW": "wide", "RW": "wide", "LF": "wide", "RF": "wide"}


def surplus(ball, p, opponents):
    """三个条件里最紧的那个还富余多少；大于等于 0 就是空着。"""
    d = math.dist(ball, p)
    flight = d / V_BALL
    time = min(math.dist(o, p) for o in opponents) / V_RUN + REACT - flight - TIME_MIN
    lane = 9.0
    n = max(int(d), 2)
    for i in range(1, n):
        q = (ball[0] + (p[0] - ball[0]) * i / n, ball[1] + (p[1] - ball[1]) * i / n)
        lane = min(lane, min(math.dist(o, q) for o in opponents) / V_RUN + REACT - flight * i / n)
    ahead = min((math.dist(o, p) for o in opponents if o[0] > p[0] and abs(o[1] - p[1]) <= o[0] - p[0]), default=99.0)
    return min(time, lane - LANE_MIN, (ahead - AHEAD_MIN) / 10)


def project(pos, pan, tilt, zoom, x, y):
    qx, qy, qz = x - pos[0], y - pos[1], -pos[2]
    sp, cp, st, ct = math.sin(pan), math.cos(pan), math.sin(tilt), math.cos(tilt)
    depth = qx * sp * ct + qy * cp * ct - qz * st
    right = qx * cp - qy * sp
    up = qx * sp * st + qy * cp * st + qz * ct
    return zoom * right / depth, -zoom * up / depth


def solve_camera(pos, corners, guess=None):
    """由镜头范围的四个角求摇摆、俯仰和焦距。上边两个角被数据截在场外 5 米，只用它们的左右位置。"""
    tl, tr, br, bl = corners

    def residual(p):
        a, b = project(pos, *p, *bl), project(pos, *p, *br)
        return [a[0] + .5, a[1] - HALF_H, b[0] - .5, b[1] - HALF_H, project(pos, *p, *tl)[0] + .5, project(pos, *p, *tr)[0] - .5]

    if guess is None:
        mx, my = (bl[0] + br[0]) / 2 - pos[0], (bl[1] + br[1]) / 2 - pos[1]
        guess = [math.atan2(mx, my), math.atan2(pos[2], math.hypot(mx, my)) - .1, 2.0]
    p = list(guess)
    for _ in range(40):
        r = residual(p)
        cols = []
        for k, h in enumerate((1e-5, 1e-5, 1e-4)):
            q = p[:]
            q[k] += h
            cols.append([(b - a) / h for a, b in zip(r, residual(q))])
        m = [[sum(a * b for a, b in zip(cols[i], cols[j])) for j in range(3)] + [-sum(a * b for a, b in zip(cols[i], r))] for i in range(3)]
        for i in range(3):
            t = max(range(i, 3), key=lambda k: abs(m[k][i]))
            m[i], m[t] = m[t], m[i]
            for k in range(3):
                if k != i:
                    f = m[k][i] / m[i][i]
                    m[k] = [a - f * b for a, b in zip(m[k], m[i])]
        s = [m[i][3] / m[i][i] for i in range(3)]
        scale = max(1, abs(s[0]) / .3, abs(s[1]) / .2, abs(s[2]) / 1.5)
        p = [a + b / scale for a, b in zip(p, s)]
        p[2] = max(p[2], .3)
        if max(map(abs, s)) < 1e-8:
            break
    return p, max(map(abs, residual(p)))


def fetch(url, path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print("下载", url)
        urllib.request.urlretrieve(url, path)
    return path


def load(match, folder):
    name = lambda kind: os.path.join(folder, f"{match}.{kind}")
    info = json.load(open(fetch(f"{RAW}/{match}/{match}_match.json", name("match.json")), encoding="utf-8"))
    phases = list(csv.DictReader(open(fetch(f"{RAW}/{match}/{match}_phases_of_play.csv", name("phases.csv")), encoding="utf-8")))
    track = fetch(f"{LFS}/{match}/{match}_tracking_extrapolated.jsonl", name("jsonl"))
    return info, phases, track


def build(use, view, match, freeze, folder):
    info, phases, track = load(match, folder)
    first, last = freeze - BEFORE - 1, freeze + (AFTER if use == "practice" else 0) + 1
    frames = {}
    for line in open(track, encoding="utf-8"):
        d = json.loads(line)
        if first <= d["frame"] <= last:
            frames[d["frame"]] = d
        elif d["frame"] > last:
            break
    phase = next(p for p in phases if int(p["frame_start"]) <= freeze <= int(p["frame_end"]))
    attack, sign = int(phase["team_in_possession_id"]), 1 if phase["attacking_side"] == "left_to_right" else -1
    length, width = info["pitch_length"], info["pitch_width"]
    players = {p["id"]: p for p in info["players"]}
    turn = lambda x, y: (sign * x + length / 2, width / 2 - sign * y)      # 统一成持球方向 x 增大的方向进攻

    picked = list(range(freeze - BEFORE, last, STEP))
    pick_xy = lambda f, i: next((q["x"], q["y"]) for q in frames[f]["player_data"] if q["player_id"] == i)

    def smooth(get, f):
        near = [get(k) for k in (f - 1, f, f + 1) if k in frames] if f != freeze else [get(f)]
        return tuple(sum(v[k] for v in near) / len(near) for k in (0, 1))

    r1 = lambda p: [round(p[0], 1), round(p[1], 1)]
    sides = {"blue": [], "red": []}
    for q in frames[freeze]["player_data"]:
        i, p = q["player_id"], players[q["player_id"]]
        path = [r1(turn(*smooth(lambda f, i=i: pick_xy(f, i), f))) for f in picked]
        sides["blue" if p["team_id"] == attack else "red"].append(
            {"n": p["number"], "gk": p["player_role"]["acronym"] == "GK", "role": p["player_role"]["acronym"], "p": path})
    ball = [r1(turn(*smooth(lambda f: (frames[f]["ball_data"]["x"], frames[f]["ball_data"]["y"]), f))) for f in picked]

    k = BEFORE // STEP
    carrier_id = frames[freeze]["possession"]["player_id"]
    carrier = players[carrier_id]["number"]
    reds = [p["p"][k] for p in sides["red"]]
    room = {p["n"]: surplus(ball[k], p["p"][k], reds) for p in sides["blue"] if p["n"] != carrier}
    keeper = next(p["n"] for p in sides["blue"] if p["gk"])
    outfield = {n: v for n, v in room.items() if n != keeper}
    free = [n for n, v in outfield.items() if v >= 0] or [keeper]
    answer = free[0]
    rest = max(v for n, v in outfield.items() if n != answer)
    assert len(free) == 1 and room[answer] >= .15 and rest <= -.35, (match, freeze, free, room)

    receiver = None
    for f in range(freeze + 1, freeze + 60):
        i = ((frames.get(f) or {}).get("possession") or {}).get("player_id")
        if i and i != carrier_id:
            receiver = {"n": players[i]["number"], "same": players[i]["team_id"] == attack, "t": round((f - freeze) / 10, 1)}
            break

    minute, second = frames[freeze]["timestamp"].split(":")[1:3]
    hour = int(frames[freeze]["timestamp"].split(":")[0])
    scene = {
        "id": f"{match}-{freeze}", "use": use, "view": view,
        "match": f"{info['home_team']['short_name']} 对 {info['away_team']['short_name']}", "date": info["date_time"][:10],
        "clock": f"{hour * 60 + int(minute)}:{int(float(second)):02d}", "pitch": [length, width], "freeze": k,
        "carrier": carrier, "answer": answer, "kind": KIND.get(next(p["role"] for p in sides["blue"] if p["n"] == answer), "midfield"),
        "ball": ball, **{s: [{a: b for a, b in p.items() if a != "role"} for p in sorted(v, key=lambda p: p["n"])] for s, v in sides.items()},
    }
    if use == "practice":
        scene["next"] = receiver
    if view == "tv":
        known, guess, worst = {}, None, 0
        for i, f in enumerate(picked):
            c = frames[f]["image_corners_projection"]
            if None in c.values():
                continue
            guess, err = solve_camera(CAMERAS[match], [(c[f"x_{n}"], c[f"y_{n}"]) for n in ("top_left", "top_right", "bottom_right", "bottom_left")], guess)
            known[i], worst = guess, max(worst, err)
        assert k in known and worst < .03, (match, freeze, worst)
        # 开头缺镜头多半是刚从特写切回来，让镜头先停住；中途缺得多就换一个画面
        gap = max(b - a for a, b in zip([*known], [*known][1:] + [len(picked)]))
        assert min(known) <= 7 and gap <= 3, (match, freeze, "镜头范围缺得太多", min(known), gap)

        def at(i):
            lo, hi = max((j for j in known if j <= i), default=min(known)), min((j for j in known if j >= i), default=max(known))
            t = 0 if hi == lo else (i - lo) / (hi - lo)
            return [a + (b - a) * t for a, b in zip(known[lo], known[hi])]

        full = [at(i) for i in range(len(picked))]
        ease = lambda j: [round(sum(v[j] for v in full[max(0, i - 1):i + 2]) / len(full[max(0, i - 1):i + 2]), 4) for i in range(len(full))]
        scene["cam"] = {"pos": CAMERAS[match], "sign": sign, "pan": ease(0), "tilt": ease(1), "zoom": ease(2)}
    print(f"{use:8} {view:3} {scene['id']:14} {scene['clock']:>6} {carrier:>2} -> {answer:<2} {scene['kind']:10} 富余 {room[answer]:.2f}  次选 {rest:.2f}")
    return scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, ".cache", "skillcorner"))
    folder = ap.parse_args().data_dir
    os.makedirs(folder, exist_ok=True)
    scenes = [build(*p, folder) for p in PICKS]
    data = {"source": "SkillCorner Open Data, https://github.com/SkillCorner/opendata (MIT)", "fps": 10 / STEP, "scenes": scenes}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print("写好", len(scenes), "个画面：", os.path.relpath(OUT, ROOT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
