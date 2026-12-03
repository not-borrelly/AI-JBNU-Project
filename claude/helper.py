"""Offline helper for Claude's direct control through ctl.py: vision and kinematics only, never touches the robot.
usage: python helper.py '<json>'   -> prints one JSON line. Same geometry as robot/collect.py (solve_box, align)."""
import json, sys, os
import cv2, numpy as np
sys.path.insert(0, os.environ.get("AGENT2VLA_CODE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "robot")))
from config import HERE, WORK, FOLLOWER_CALIB, setup_file
from kin import Arm

cal = json.load(open(FOLLOWER_CALIB))
lim = {k: (-(c["range_max"] - c["range_min"]) * 360 / 4095 / 2 * 0.97, (c["range_max"] - c["range_min"]) * 360 / 4095 / 2 * 0.97) for k, c in cal.items()}
mid = {m: (2047 - (c["range_min"] + c["range_max"]) / 2) * 360 / 4095 for m, c in cal.items() if m != "gripper"}
arm = Arm(str(HERE / "so101.urdf"), lim)
H = np.array(json.load(open(setup_file("homography.json")))["H_robot_to_px"]); Hi = np.linalg.inv(H)
pp = json.load(open(WORK / "collect" / "paper_pose.json")); R, t = np.array(pp["R"]), np.array(pp["t"])
cc = json.load(open(WORK / "collect" / "cube_calib.json"))
_ct = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrist_tgt.json")    # Claude's own wrist target, from claude calibration
if os.path.exists(_ct): cc["claude_tgt"] = json.load(open(_ct))["tgt"]
OFF_G = np.array([38.5, -5.7, -3.6]) / 1000
XIMG_G = np.array([0.991, -0.1, -0.084]); YIMG_G = np.array([-0.095, -0.994, 0.053])
try:
    _wc = json.load(open(setup_file("wrist_cam.json"))); XIMG_G, YIMG_G = np.array(_wc["XIMG_G"]), np.array(_wc["YIMG_G"]); cc["pxmm"] = _wc["pxmm"]
except FileNotFoundError: pass
O = np.array([144.3, -90.8]); EDGES = np.linspace(-40, 40, 4)
HUES = {"red": [(0, 9), (166, 180)], "yellow": [(20, 36)], "orange": [(9, 19)], "green": [(40, 85)], "blue": [(95, 130)], "white": None}


def mask_of(img, color, top):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hm = np.zeros(h.shape, bool)
    for lo, hi in HUES[color]: hm |= (h >= lo) & (h <= hi)
    smin = {"red": 90 if top else 110, "yellow": 140, "orange": 150, "green": 120, "blue": 150}[color]
    vmin = 50 if color == "blue" else 90
    return (hm & (s > smin) & (v > vmin)).astype(np.uint8) * 255


def white_stickers(s, v):
    """Wrist view: each white sticker is its own small square (black lines split them); the top face is the biggest group."""
    wm = ((s < 22) & (v > 105)).astype(np.uint8) * 255
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_, lab = cv2.connectedComponents(wm)                                 # stickers sit inside the black frame, inside the paper:
    cs = []                                                               # every component, not only outermost outlines
    for i in range(1, n_):
        m = (lab == i).astype(np.uint8)
        if 800 < m.sum() < 15000: cs += cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][:1]
    st = []
    for c in cs:
        a = cv2.contourArea(c)
        if not 800 < a < 15000: continue
        (cx, cy), (w, h), _ = cv2.minAreaRect(c)
        if max(w, h) > 1.7 * max(1, min(w, h)) or a < 0.75 * w * h: continue
        st.append((np.array([cx, cy]), np.sqrt(a), c))
    seen = [int(x[1] ** 2) for x in st]
    best = []
    for i in range(len(st)):                                             # grow a group from each sticker
        g = [i]; changed = True
        while changed:
            changed = False
            for j in range(len(st)):
                if j not in g and any(np.linalg.norm(st[j][0] - st[k][0]) < 1.9 * max(st[j][1], st[k][1]) for k in g): g.append(j); changed = True
        if len(g) > len(best): best = g
    if len(best) < 3: return None, seen
    f = cv2.convexHull(np.vstack([st[k][2] for k in best])); (cx, cy), (w2, h2), ang = cv2.minAreaRect(f)
    return {"c": [cx, cy], "size": [w2, h2], "ang": ((ang + 45) % 90) - 45, "area": cv2.contourArea(f), "n": len(best), "box": cv2.boxPoints(((cx, cy), (w2, h2), ang)).tolist()}, seen


def find_white(img, top, roi=None):
    """White face up: find the cube by its black plastic frame, then the white stickers inside it (the top face)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); s, v = hsv[..., 1], hsv[..., 2]
    if not top: return white_stickers(s, v)
    dark = ((v < (80 if top else 60)) & (s < 120)).astype(np.uint8) * 255
    if roi is not None:
        rm = np.zeros_like(dark); cv2.fillPoly(rm, [np.int32(roi)], 255); dark &= rm
    k = 9 if top else 31
    body = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cs, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lo, hi = (900, 9000) if top else (15000, 500000); H_ = img.shape[0]; best = None; seen = []
    for c in cs:
        a = cv2.contourArea(c)
        if a > 300: seen.append(int(a))
        if not lo < a < hi: continue
        x, y, w, h = cv2.boundingRect(c)
        if not top and y + h > H_ - 8: continue                       # gripper fingers reach the bottom edge
        if max(w, h) > 1.8 * max(1, min(w, h)): continue
        m = np.zeros_like(dark); cv2.drawContours(m, [c], -1, 255, -1)
        wh = ((s < 60) & (v > 140) & (m > 0)).astype(np.uint8) * 255
        wh = cv2.morphologyEx(wh, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        ws, _ = cv2.findContours(wh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ws = [w for w in ws if cv2.contourArea(w) > 0.015 * a]                 # every white sticker (black lines split them)
        if not ws: continue
        f = cv2.convexHull(np.vstack(ws)); fa = cv2.contourArea(f)
        if fa < 0.25 * a: continue
        (cx, cy), (w2, h2), ang = cv2.minAreaRect(f)
        if best is None or fa > best["area"]: best = {"c": [cx, cy], "size": [w2, h2], "ang": ((ang + 45) % 90) - 45, "area": fa, "box": cv2.boxPoints(((cx, cy), (w2, h2), ang)).tolist()}
    return best, seen


def find(img, color, top, roi=None):
    if color == "white": return find_white(img, top, roi)
    m = mask_of(img, color, top); k = 7 if top else 25
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3) if top else (9, 9), np.uint8))
    if roi is not None:
        rm = np.zeros_like(m); cv2.fillPoly(rm, [np.int32(roi)], 255); m &= rm
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lo, hi = (500, 6000) if top else (8000, 400000); best = None; seen = []
    for c in cs:
        a = cv2.contourArea(c)
        if a > 200: seen.append(int(a))
        if not lo < a < hi: continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if max(w, h) > 1.7 * max(1, min(w, h)): continue
        if best is None or a > best["area"]: best = {"c": [cx, cy], "size": [w, h], "ang": ((ang + 45) % 90) - 45, "area": a, "box": cv2.boxPoints(((cx, cy), (w, h), ang)).tolist()}
    return best, seen


def px2rb(u, v): p = Hi @ [u, v, 1]; return p[:2] / p[2]
def rb2px(x, y): p = H @ [x, y, 1]; return p[:2] / p[2]
def to_paper(r): return R.T @ (np.asarray(r, float) - t)
def to_robot(p): return R @ np.asarray(p, float) + t
def region(r):
    d = to_paper(r) - O; return int(np.clip(np.searchsorted(EDGES, np.degrees(np.arctan2(d[0], d[1]))), 1, 3)), float(np.hypot(*d))


def solve_box(c, roll, seed=None):
    """Tip target and joints that put the grasp point at c (mm, robot frame) with the gripper pointing down. Strict, like ctl.py."""
    tip = np.array(c, float); q = None
    for _ in range(3):
        if seed is not None:
            q, e, ang = arm.ik(tip, seed)
            if not (e <= 3 and ang <= 8): q, e, ang = arm.ik_best(tip)
        else: q, e, ang = arm.ik_best(tip)
        _, _, G = arm.fk({**q, "wrist_roll": roll}); tip = np.array(c) - G[:3, :3] @ OFF_G * 1000
    q, e, ang = arm.ik_best(tip)
    ok = bool(e <= 3 and ang <= 8 and np.hypot(tip[0], tip[1]) >= 150 and not (q["shoulder_pan"] > 55 and np.hypot(tip[0], tip[1]) < 220))
    return {"tip": [round(float(x), 1) for x in tip], "q": {k: round(float(v), 1) for k, v in q.items()}, "err": round(float(e), 2), "tilt": round(float(ang), 1), "ok": ok}, G


def roll_for(edge, q):
    best = None
    for r in np.arange(-90, 90.5, 1.0):
        _, _, G = arm.fk({**q, "wrist_roll": r}); v = G[:3, :3] @ XIMG_G; v = v[:2] / np.linalg.norm(v[:2])
        s = min(abs(v @ edge), abs(v @ np.array([-edge[1], edge[0]])))
        if best is None or s < best[0] - 1e-3: best = (s, r)
    return float(best[1])


def wrap90(r): return ((r + 45) % 90) - 45


a = json.loads(sys.argv[1]); op = a["op"]; out = {"op": op}
if "img" in a and not os.path.isabs(a["img"]): a["img"] = str(WORK / a["img"])   # paths relative to AGENT2VLA_WORK
if op == "top":
    img = cv2.imread(a["img"]); roi = np.array([rb2px(*to_robot(p)) for p in [(0, 0), (297, 0), (297, 210), (0, 210)]])
    out["found"] = {}
    for color in a.get("colors", ["red", "yellow", "orange", "green", "blue", "white"]):
        d, seen = find(img, color, True, roi)
        if d is None: continue
        c = px2rb(*d["c"]); pp_ = to_paper(c)
        if min(np.hypot(*(pp_ - np.array(k))) for k in [(0, 0), (297, 0), (297, 210), (0, 210)]) < 40: continue   # corner markers
        c = px2rb(*d["c"]); ang = np.radians(d["ang"]); e = px2rb(d["c"][0] + 40 * np.cos(ang), d["c"][1] + 40 * np.sin(ang)) - c; e /= np.linalg.norm(e)
        reg, rr = region(c)
        out["found"][color] = {"px": [round(x) for x in d["c"]], "area": round(d["area"]), "size": [round(x) for x in d["size"]], "robot": [round(float(x), 1) for x in c], "r_base": round(float(np.hypot(*c))), "edge": [round(float(x), 3) for x in e], "region": reg}
        cv2.polylines(img, [np.int32(d["box"])], True, (255, 0, 255), 2); cv2.putText(img, color, (int(d["c"][0]) + 30, int(d["c"][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    cv2.polylines(img, [np.int32(roi)], True, (0, 255, 255), 1); cv2.imwrite(a["img"].replace(".jpg", "_det.jpg"), img)
elif op == "plan":      # choose a wrist roll for a cube at c with top-view edge direction, and check heights
    c = np.array(a["c"], float); e = np.array(a["edge"], float)
    q0 = arm.ik_best(np.array([c[0], c[1], 40.0]))[0]; base = roll_for(e, q0); out["base_roll"] = base; out["options"] = []
    for d in (0, 90, -90):
        r = wrap90(base) + d
        if abs(r) > 60: continue
        hs = {z: solve_box((c[0], c[1], z), r)[0] for z in a.get("heights", [60, 40, 0])}
        out["options"].append({"roll": round(float(r), 1), "ok": all(h["ok"] for h in hs.values()), "h": {str(z): h for z, h in hs.items()}})
elif op == "box":       # tip target for grasp point c at roll
    s, G = solve_box(a["c"], a["roll"]); out.update(s)
elif op == "wrist":     # where is the cube in the wrist image, and what correction does collect.py's align() make
    img = cv2.imread(a["img"]); d, seen = find(img, a["color"], False); out["blobs"] = seen
    if a.get("px"):                                                       # Claude read the face centre from the picture itself
        d = {"c": list(map(float, a["px"])), "ang": float(a.get("lean", 0)), "area": 0, "size": [0, 0], "box": [[0, 0]] * 4}
    if d is None: out["found"] = False
    else:
        tg = a.get("tgt") or cc.get("claude_tgt") or cc["tgt"]
        u, v = d["c"]; dx, dy = u - tg[0], v - tg[1]; lean = d["ang"]; roll = a["roll"]; cx, cy = a["c"][:2]
        out.update(found=True, px=[round(u), round(v)], tgt=tg, err_px=round(max(abs(dx), abs(dy))), lean=round(lean, 1), area=round(d["area"]), size=[round(x) for x in d["size"]])
        if abs(lean) >= 6:
            nr = roll - 0.6 * lean
            if abs(nr) > 60: nr = wrap90(nr)
            out.update(action="roll", roll=round(float(nr), 1), c=[cx, cy])
        elif max(abs(dx), abs(dy)) < 25: out.update(action="done", roll=roll, c=[cx, cy])
        else:
            s, G = solve_box((cx, cy, a.get("z", 40)), roll)
            xw = G[:3, :3] @ XIMG_G; xw = xw[:2] / np.linalg.norm(xw[:2]); yw = G[:3, :3] @ YIMG_G; yw = yw[:2] / np.linalg.norm(yw[:2])
            n = np.array([cx, cy]) - 0.8 * (xw * dx + yw * dy) / cc["pxmm"]
            out.update(action="shift", roll=roll, c=[round(float(n[0]), 1), round(float(n[1]), 1)])
        cv2.polylines(img, [np.int32(d["box"])], True, (255, 0, 255), 3); cv2.drawMarker(img, tuple(int(x) for x in tg), (0, 255, 0), cv2.MARKER_CROSS, 40, 3)
        cv2.imwrite(a["img"].replace(".jpg", "_det.jpg"), img)
elif op == "info":
    out.update(mid={k: round(v, 1) for k, v in mid.items()}, cube_calib=cc, region_centers={str(i): [round(float(x)) for x in to_robot(O + 225 * np.array([np.sin(np.radians(g)), np.cos(np.radians(g))]))] for i, g in ((1, -26.7), (2, 0), (3, 26.7))})
print(json.dumps(out))
