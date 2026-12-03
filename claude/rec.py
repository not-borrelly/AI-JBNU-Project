#!/usr/bin/env python3
"""General-purpose demonstration recorder for the SO-101 (agent2vla), built on robot/ctl.py.

The motion code is robot/ctl.py's, unchanged in behaviour: commands are streamed at 50 Hz with a cosine profile,
every move ends with a 0.3 s settle, pose keeps the commanded tip position (cur_xyz) and the IK seed between moves,
snap flushes the camera before taking a picture, start-up unfolds joint by joint and the end folds the arm.
On top of that it records LeRobot episodes at 30 Hz in the same format as robot/collect.py (state, action, top +
wrist video 640x360), so the episodes can be merged with the original training data for SmolVLA fine-tuning.

Any controller can drive it - Claude, a script, a keyboard jog pad - by writing a command file into
recorder/io/ (under AGENT2VLA_WORK) and reading the reply. Every file io/cmd*.json is a separate client: cmd.json is answered in out.json,
cmd_app.json in out_app.json, and so on. Commands are {"id": N, "op": ...}; replies echo the id.
Scripts written for ctl.py (pose, joint, snap, fold) work unchanged.

  ctl.py ops : pose  {xyz:[x,y,z] tip mm, roll, grip, secs, n}   joint {q:{motor: deg}, secs}   snap {tag}   fold
  added      : path  {points:[{xyz, roll, grip}, ...], speed mm/s, secs}   one smooth move through all points, no stops
               jog   {d:[dx,dy,dz] mm, droll, dgrip, secs}             small relative move (keyboard teleoperation)
               home  {grip}                                            the HOME pose training episodes start and end in
               rec_start {task, source}   rec_stop {keep, note}   status   stop (no-op: motions are short and blocking)

Recording: only frames taken while a command moves the arm are kept, plus the first --idle-keep seconds of each
0.3 s settle, so time spent between commands (a controller thinking) never reaches the data. Each kept episode is
its own small dataset under datasets/<session>/ep_NNN; rec_merge.py combines them.
Safety added to ctl.py: workspace check on pose/path/jog (refused before moving); while recording, a contact stop
(commanded vs measured joints, collect.py thresholds). Ctrl+C / SIGTERM: the episode in progress is discarded, the
arm folds and is released.
"""
import argparse, json, os, re, shutil, signal, socket, struct, sys, threading, time
from pathlib import Path

HERE_REC = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("AGENT2VLA_CODE", str(HERE_REC.parent / "robot" / "common")))
import cv2, numpy as np
from config import HERE, WORK, FOLLOWER_PORT, FOLLOWER_ID, robot_cams, open_camera, robot_lock
from kin import Arm
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ap = argparse.ArgumentParser(description="general-purpose demonstration recorder (ctl.py + recording)")
ap.add_argument("--session", default=time.strftime("rec_%m%d_%H%M"), help="folder name under recorder/datasets/")
ap.add_argument("--idle-keep", type=float, default=0.2, help="seconds of each post-move settle kept in a recording")
ap.add_argument("--view", default=None, help="HOST:PORT of a running robot/viewer.py")
A = ap.parse_args()

FPS, CTL_HZ = 30, 50                       # recording rate, command rate (ctl.py)
ZMIN, RMIN, RMAX = -6.0, 140.0, 330.0      # tip workspace for pose/path/jog (mm, robot frame)
THR = {"shoulder_pan": 10, "shoulder_lift": 10, "elbow_flex": 10, "wrist_flex": 10, "wrist_roll": 12}
R = WORK / "recorder"; IO = R / "io"; DS = R / "datasets" / A.session
IO.mkdir(parents=True, exist_ok=True); DS.mkdir(parents=True, exist_ok=True)
for f in list(IO.glob("cmd*.json")) + list(IO.glob("out*.json")): f.unlink()
STATUS = IO / "status.json"
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

quit_req = []
signal.signal(signal.SIGINT, lambda *_: quit_req.append("interrupted"))
signal.signal(signal.SIGTERM, lambda *_: quit_req.append("terminated"))

# ---------------------------------------------------------------- robot (as ctl.py)
robot_lock()
fol = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id=FOLLOWER_ID)); fol.connect(calibrate=False)
cal = fol.bus.calibration; M = list(fol.bus.motors)
lim = {k: (-(c.range_max - c.range_min) * 360 / 4095 / 2 * 0.97, (c.range_max - c.range_min) * 360 / 4095 / 2 * 0.97) for k, c in cal.items()}
arm = Arm(str(HERE / "so101.urdf"), lim)
o = fol.get_observation(); last = np.array([o[f"{m}.pos"] for m in M])
cur_xyz = None; seed = None
mid = {m: (2047 - (c.range_min + c.range_max) / 2) * 360 / 4095 for m, c in cal.items() if m != "gripper"}; mid["gripper"] = 5
rest = {**mid, "shoulder_lift": -64, "elbow_flex": 78, "wrist_flex": 72, "gripper": 3}
HOME = {**mid, "shoulder_pan": -85, "wrist_flex": mid["wrist_flex"] + 60, "wrist_roll": 0, "gripper": 3}   # collect.py HOME


class Cam:
    """Keeps the newest frame of one camera (needed for 30 Hz recording; ctl.py reads on demand)."""
    def __init__(self, src):
        self.c = open_camera(src); self.f, self.t, self.run = None, 0.0, True
        threading.Thread(target=self._loop, daemon=True).start()
        t0 = time.time()
        while self.f is None:
            if time.time() - t0 > 10: raise RuntimeError(f"camera {src} gives no image")
            time.sleep(0.05)
    def _loop(self):
        while self.run:
            ok, f = self.c.read()
            if ok: self.f, self.t = f, time.time()
    def get(self, fresh_after=None):
        t0 = time.time()
        while fresh_after is not None and self.t < fresh_after and time.time() - t0 < 2: time.sleep(0.01)
        return self.f.copy()
    def close(self): self.run = False; time.sleep(0.1); self.c.release()


class Contact(Exception): pass


# ---------------------------------------------------------------- recording
rec = None; kept = sum(1 for p in DS.glob("ep_*") if (p / "meta" / "info.json").exists())
FEATS = {"observation.state": {"dtype": "float32", "shape": (6,), "names": M},
         "action": {"dtype": "float32", "shape": (6,), "names": M},
         "observation.images.top": {"dtype": "video", "shape": (360, 640, 3), "names": ["height", "width", "channels"]},
         "observation.images.wrist": {"dtype": "video", "shape": (360, 640, 3), "names": ["height", "width", "channels"]}}
frame_due = [0.0]; streak = [0]; prev_act = [None]


def tick(act, idle_since=None):
    """Called at every 50 Hz command step: takes a 30 Hz frame when one is due (and checks for contact)."""
    if not rec: return
    now = time.time()
    if now < frame_due[0]: return
    frame_due[0] = max(frame_due[0] + 1 / FPS, now)
    if idle_since is not None and now - idle_since > A.idle_keep: return
    o_ = fol.get_observation(); st = np.array([o_[f"{m}.pos"] for m in M], np.float32)
    if idle_since is None:                                                  # moving: commanded vs measured
        vel = np.zeros(len(M)) if prev_act[0] is None else np.abs(act - prev_act[0]) * FPS
        hit = [m for j, m in enumerate(M) if m in THR and abs(act[j] - st[j]) > THR[m] + 0.15 * vel[j]]
        streak[0] = streak[0] + 1 if hit else 0
        if streak[0] >= 2: streak[0] = 0; raise Contact(f"contact {hit}")
    prev_act[0] = np.array(act, float)
    imgs = {n: cv2.cvtColor(cv2.resize(cams[n].get(), (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for n in ("top", "wrist")}
    rec["ds"].add_frame({"observation.state": st, "action": np.asarray(act, np.float32),
                         "observation.images.top": imgs["top"], "observation.images.wrist": imgs["wrist"], "task": rec["task"]})
    rec["frames"] += 1


def rec_start(c):
    global rec
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if rec: raise RuntimeError("already recording; rec_stop first")
    task = str(c.get("task", "")).strip()
    if not 3 <= len(task) <= 200: raise RuntimeError("task must be a sentence of 3-200 characters")
    i = 0
    while (DS / f"ep_{i:03d}").exists(): i += 1
    root = DS / f"ep_{i:03d}"
    ds = LeRobotDataset.create(repo_id=f"local/{A.session}_ep{i:03d}", fps=FPS, features=FEATS, root=root, robot_type="so101_follower",
                               use_videos=True, image_writer_threads=4)
    rec = {"ds": ds, "root": root, "task": task, "source": str(c.get("source", "unknown"))[:40], "frames": 0, "t0": time.time()}
    frame_due[0] = 0.0; prev_act[0] = None; streak[0] = 0
    log(f"REC start ep_{i:03d} [{rec['source']}] {task}")
    return {"episode": root.name}


def rec_stop(c):
    global rec, kept
    if not rec: raise RuntimeError("not recording")
    r, rec = rec, None; keep = bool(c.get("keep", True)); n = r["frames"]; why = ""
    if keep and n < 15: keep, why = False, f"too short ({n} frames), discarded"
    info = {"episode": r["root"].name, "task": r["task"], "source": r["source"], "frames": n, "secs": round(n / FPS, 1),
            "wall_secs": round(time.time() - r["t0"], 1), "note": str(c.get("note", ""))[:300], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if keep:
        t0 = time.time(); r["ds"].save_episode(parallel_encoding=False); r["ds"].finalize(); kept += 1; info["kept"] = True
        log(f"REC saved {r['root'].name}: {n} frames ({n / FPS:.1f} s of motion) in {time.time() - t0:.1f} s; {kept} kept this session")
    else:
        for f in (lambda: r["ds"].clear_episode_buffer(), r["ds"].finalize):
            try: f()
            except Exception: pass
        shutil.rmtree(r["root"], ignore_errors=True); info["kept"] = False; log(f"REC discarded {r['root'].name}" + (f": {why}" if why else ""))
    with open(DS / "episodes.jsonl", "a") as fp: fp.write(json.dumps(info, ensure_ascii=False) + "\n")
    return {**info, "why": why, "kept_total": kept}


# ---------------------------------------------------------------- motion (ctl.py, plus recording ticks)
def send(v): fol.send_action({f"{m}.pos": float(x) for m, x in zip(M, v)})


def run_steps(steps, settle=0.3):
    """Send joint vectors at 50 Hz (ctl.py's rate), then settle like ctl.py. Records frames while recording."""
    global last
    nxt = time.time()
    try:
        for act in steps:
            send(act); tick(act); last = np.array(act, float)
            nxt += 1 / CTL_HZ; time.sleep(max(0.0, nxt - time.time()))
    except Contact:
        o_ = fol.get_observation(); last = np.array([o_[f"{m}.pos"] for m in M]); send(last); raise
    t0 = time.time()
    while time.time() - t0 < settle:
        tick(last, idle_since=t0); time.sleep(1 / CTL_HZ)


def go(t, secs, settle=0.3):
    """ctl.py's go(): cosine move to joint targets t over secs at 50 Hz, then 0.3 s settle."""
    b = np.array([t.get(m, v) for m, v in zip(M, last)]); a = last.copy()
    run_steps([a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * s)) for s in np.linspace(0, 1, max(2, int(secs * CTL_HZ)))], settle)


def obs():
    o_ = fol.get_observation(); return {m: round(o_[f"{m}.pos"], 1) for m in M}


def check_ws(xyz):
    x, y, z = xyz; r = float(np.hypot(x, y))
    if z < ZMIN or not RMIN <= r <= RMAX: raise RuntimeError(f"outside workspace: tip {np.round(xyz).tolist()} (z>={ZMIN:g}, {RMIN:g}<=r<={RMAX:g}; r={r:.0f})")


def solve(xyz):
    """ctl.py's solve(): IK seeded from the previous solution."""
    global seed
    if seed is not None:
        q, e, ang = arm.ik(xyz, seed)
        if e <= 3 and ang <= 8: seed = q; return q, e, ang
    q, e, ang = arm.ik_best(xyz); seed = q; return q, e, ang


def cur_tip():
    """Commanded tip position: cur_xyz if known (ctl.py), else forward kinematics of the commanded joints (roll 0, as IK)."""
    if cur_xyz is not None: return np.array(cur_xyz, float)
    return arm.fk({m: float(v) for m, v in zip(M, last) if m not in ("wrist_roll", "gripper")})[0] * 1000


def do_pose(c, settle=0.3):
    """ctl.py's pose op (+ workspace check before moving)."""
    global cur_xyz
    xyz = c["xyz"]; check_ws(xyz); L = dict(zip(M, last))
    roll = c.get("roll", L["wrist_roll"]); grip = c.get("grip", L["gripper"])
    n = c.get("n", 1) if cur_xyz is not None else 1
    p0 = np.array(cur_xyz if cur_xyz is not None else xyz, float)
    for i in range(1, n + 1):
        p = p0 + (np.array(xyz, float) - p0) * i / n
        q, e, ang = solve(p)
        if e > 5 or ang > 10: raise RuntimeError(f"IK fail {p.round(0).tolist()} err {e:.1f} tilt {ang:.1f}")
        go({**q, "wrist_roll": roll, "gripper": grip}, c.get("secs", 2) / n, settle if i == n else 0.0)
    cur_xyz = list(xyz)


def chaikin(P, it=2):
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]): Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        P = np.array(Q + [P[-1]])
    return P


def do_path(c):
    """One smooth move through several tip points (corners rounded, last point exact), IK at every 50 Hz step."""
    global cur_xyz, seed
    pts = c["points"]
    if not 1 <= len(pts) <= 30: raise RuntimeError("path needs 1-30 points")
    L = dict(zip(M, last)); p0 = cur_tip()
    W = [p0]; rolls = [L["wrist_roll"]]; grips = [L["gripper"]]
    for p in pts:
        check_ws(p["xyz"]); W.append(np.array(p["xyz"], float)); rolls.append(float(p.get("roll", rolls[-1]))); grips.append(float(p.get("grip", grips[-1])))
    W = np.array(W); wc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))]; wf = wc / max(wc[-1], 1e-6)
    P = chaikin(W); pc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; Ln = max(pc[-1], 1e-6)
    T = max(float(c.get("secs", 0)), Ln / float(c.get("speed", 100)), 0.6); seed0 = seed
    for _ in range(4):
        seed = seed0; n = max(3, int(T * CTL_HZ)); steps = []
        for u in np.linspace(0, 1, n)[1:]:
            f = 0.5 - 0.5 * np.cos(np.pi * u)
            x = np.array([np.interp(f * Ln, pc, P[:, i]) for i in range(3)])
            q, e, ang = solve(x)
            if e > 5 or ang > 10: raise RuntimeError(f"IK fail {x.round(0).tolist()} err {e:.1f} tilt {ang:.1f}")
            steps.append(np.array([q.get(m, np.interp(f, wf, rolls) if m == "wrist_roll" else np.interp(f, wf, grips)) for m in M], float))
        dq = np.abs(np.diff(np.vstack([last] + steps), axis=0))[:, :5].max() * CTL_HZ
        if dq <= 90: break
        T *= dq / 80
    else: raise RuntimeError("path too fast for the joint speed limit")
    run_steps(steps); cur_xyz = [float(v) for v in W[-1]]


def do_home(grip):
    global cur_xyz, seed
    L = dict(zip(M, last))
    if abs(L["wrist_roll"]) > 0.5: go({**L, "wrist_roll": 0}, 0.8, 0)
    L = dict(zip(M, last))
    if L["elbow_flex"] > mid["elbow_flex"] + 15 or L["shoulder_lift"] > mid["shoulder_lift"] + 15:
        go({**L, "shoulder_lift": mid["shoulder_lift"], "elbow_flex": mid["elbow_flex"], "wrist_flex": mid["wrist_flex"] + 60}, 1.5, 0)
    go({**HOME, "gripper": L["gripper"] if grip is None else grip}, 1.5); cur_xyz = None; seed = None


def staged(t, order):
    for m in order: go({**dict(zip(M, last)), m: t[m]}, 1.8)


# ---------------------------------------------------------------- commands
fold_wait = []


def write_out(name, r):
    p = IO / name; tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); os.replace(tmp, p)


def status(measured=False):
    q = obs() if measured else {m: round(float(v), 1) for m, v in zip(M, last)}
    return {"session": A.session, "kept": kept, "moving": False, "obs": q, "xyz": cur_xyz,
            "rec": None if not rec else {"episode": rec["root"].name, "task": rec["task"], "source": rec["source"], "frames": rec["frames"], "secs": round(rec["frames"] / FPS, 1)}}


def handle(c):
    global cur_xyz
    op = c["op"]
    if op == "pose": do_pose(c)
    elif op == "joint":
        go({**dict(zip(M, last)), **c["q"]}, c.get("secs", 2))
        if any(k in c["q"] for k in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]): cur_xyz = None
    elif op == "snap":                                                        # ctl.py flushes 8 frames (~0.27 s) first
        tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(c.get("tag", "snap")))[:60]; t = time.time() + 0.27
        for n in ("top", "wrist"): cv2.imwrite(str(IO / f"{tag}_{n}.jpg"), cams[n].get(fresh_after=t))
    elif op == "path": do_path(c)
    elif op == "jog":
        L = dict(zip(M, last)); d = np.array(c.get("d", [0, 0, 0]), float); secs = float(c.get("secs", 0.2))
        roll = L["wrist_roll"] + float(c.get("droll", 0)); grip = min(100, max(0, L["gripper"] + float(c.get("dgrip", 0))))
        if np.any(d): do_pose({"xyz": [float(v) for v in cur_tip() + d], "roll": roll, "grip": grip, "secs": secs}, settle=0.0)
        else: go({**L, "wrist_roll": roll, "gripper": grip}, secs, 0.0)
    elif op == "home": do_home(c.get("grip", 3))
    elif op == "rec_start": return rec_start(c)
    elif op == "rec_stop": return rec_stop(c)
    elif op == "status": return status(measured=True)
    elif op == "stop": return status(measured=True)
    else: raise RuntimeError(f"unknown op {op!r}")
    return status(measured=True)                                              # measured joints, as ctl.py (gripper check!)


def poll_commands():
    for p in sorted(IO.glob("cmd*.json")):
        try: c = json.loads(p.read_text())
        except (OSError, ValueError):
            try:
                if time.time() - p.stat().st_mtime > 1.0:                   # not half written but broken: answer and drop it
                    p.unlink(missing_ok=True); write_out("out" + p.name[3:], {"id": None, "ok": False, "err": "command is not valid JSON"}); log("CMD invalid JSON dropped")
            except OSError: pass
            continue
        p.unlink(missing_ok=True); out = "out" + p.name[3:]; cid = c.get("id"); op = c.get("op")
        if op == "fold": fold_wait.append((out, cid)); quit_req.append("fold"); log("CMD fold"); return
        try: r = handle(c); write_out(out, {"id": cid, "ok": True, **r}); res = "ok"
        except Exception as ex:
            write_out(out, {"id": cid, "ok": False, "err": str(ex), **status(measured=True)}); res = f"error: {ex}"
        if op not in ("status", "jog", "stop") or res.startswith("error"): log("CMD", json.dumps({k: v for k, v in c.items() if k != "id"})[:160], "->", res)


def view_loop(addr):
    try:
        h, p = addr.rsplit(":", 1); s = socket.create_connection((h, int(p)), timeout=3)
    except OSError as ex: log("viewer not reachable:", ex); return
    while not quit_req:
        try:
            im = np.hstack([cv2.resize(cams[n].get(), (640, 360)) for n in ("top", "wrist")])
            if rec: txt, col = f"REC {rec['frames'] / FPS:5.1f}s  {rec['task']}", (40, 40, 255); cv2.circle(im, (20, 24), 8, col, -1)
            else: txt, col = f"recorder ready  ({kept} saved)", (255, 255, 255)
            cv2.putText(im, txt, (36, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes(); s.sendall(struct.pack(">I", len(b)) + b)
        except OSError: return
        time.sleep(0.1)


# ---------------------------------------------------------------- main
cams = {}; stop_why = "fold"
try:
    staged(mid, ["elbow_flex", "wrist_flex", "shoulder_lift", "shoulder_pan", "wrist_roll", "gripper"])     # ctl.py start-up
    idx = robot_cams(); cams = {n: Cam(idx[n]) for n in ("top", "wrist")}
    if A.view: threading.Thread(target=view_loop, args=(A.view,), daemon=True).start()
    log(f"READY session {A.session}; datasets in {DS}; commands in {IO}/cmd*.json")
    write_out("out.json", {"id": 0, "ok": True, **status(measured=True)})
    k = 0
    while not quit_req:
        poll_commands()
        k += 1
        if k % 5 == 0: write_out("status.json", {**status(), "t": time.time()})
        time.sleep(0.1)                                                       # ctl.py polls every 0.1 s
    stop_why = quit_req[0]
except Exception as ex:
    import traceback; traceback.print_exc(); stop_why = f"error: {ex!r}"
finally:
    if rec:
        try: rec_stop({"keep": False, "note": f"recorder ended ({stop_why})"})
        except Exception as ex: log("discard failed", ex)
    log(f"ending ({stop_why}): folding the arm")
    try:                                                                      # ctl.py's fold
        go({**dict(zip(M, last)), "shoulder_lift": mid["shoulder_lift"], "elbow_flex": mid["elbow_flex"], "wrist_flex": mid["wrist_flex"]}, 3)
        staged(rest, ["shoulder_lift", "wrist_flex", "elbow_flex", "shoulder_pan", "wrist_roll", "gripper"])
    except Exception as ex: log("fold motion failed:", ex)
    try: fol.disconnect()
    except Exception as ex: log("disconnect:", ex)
    for c in cams.values(): c.close()
    end = {"id": "end", "ok": True, "why": stop_why, "kept": kept, "session": A.session}
    write_out("out.json", end); STATUS.unlink(missing_ok=True)
    for o_, i in fold_wait: write_out(o_, {**end, "id": i})
    log(f"SUMMARY session {A.session}: {kept} episodes kept in {DS}"); log("END")
