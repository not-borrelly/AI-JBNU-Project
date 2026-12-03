#!/usr/bin/env python3
"""agent2vla console: one local window to watch and drive the SO-101 arm on the robot computer (the one the arm is plugged into).

Run with launch.sh (or the desktop icon). Standard library only.
  - keeps an SSH connection to the robot computer open and reconnects by itself
  - live webcam (robot/stream.py there) and, during a run, the two robot cameras (rollout.py --view)
  - run the policy, repeated trials, demo collection, merge; live log
  - demo recorder panel: drives claude/rec.py with buttons and the keyboard (jog) and records episodes
  - force stop (SIGKILL, arm freezes in place), soft stop (SIGINT, arm returns HOME and folds)
  - deadman: if this app or the network goes away mid-run, the robot computer stops the run by itself
Settings: ~/.config/agent2vla/config.json (see config.example.json). Paths there are on the robot computer.
"""
import base64, collections, json, os, re, secrets, shlex, socket, struct, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG_DIR = Path.home() / ".config" / "agent2vla"
CFG = json.load(open(CFG_DIR / "config.json"))
HOST, USER = CFG["host"], CFG["user"]
CODE = CFG.get("code", "$HOME/AI-JBNU-Project")        # this repository on the robot computer
WORK = CFG.get("work", "$HOME/lerobot-work")           # AGENT2VLA_WORK there
POLICY = CFG.get("policy", "")                         # checkpoint folder or Hugging Face repo id for rollout/trials
WEBCAM, PORT = CFG.get("webcam", ""), int(CFG.get("port", 8765))   # room webcam on the robot computer ("" = none)
TARGET = f"{USER}@{HOST}"
APPDIR = f"{WORK}/app"
# every remote script starts with this: Python environment, work folder, policy, then the code folder
PRE = (CFG["env"] + " > /dev/null; " if CFG.get("env") else "") + f"export AGENT2VLA_WORK={WORK} POLICY={POLICY or 'none'}; cd {CODE}"
L_WEB, R_WEB, VIEW = 18090, 8090, 19877          # local webcam port, remote webcam port, robot-camera port (both sides)
SOCK = str(Path.home() / ".ssh" / "cm-agent2vla-app")
TOKEN = secrets.token_urlsafe(16)
PY_PAT = r"^[^ ]*python[0-9.]* .*(robot|claude)/(rollout|trials|collect|merge_relabel|calib_table|calib_wrist|ctl|rec|rec_merge)\.py"
ROBOT_KINDS = {"rollout", "trials", "collect", "look", "rec"}
RECDIR = f"{WORK}/recorder"

SUPERVISE = r"""#!/bin/bash
# usage: supervise.sh DEADMAN NAME CMD...   (written by the agent2vla console app)
# Runs CMD in its own process group, prints its log, and (DEADMAN=1) stops it if the caller stops sending lines.
__PRE__
A=$AGENT2VLA_WORK/app; DEADMAN=$1; NAME=$2; shift 2
args=("${@/__POLICY__/$POLICY}"); args=("${args[@]/__WORK__/$AGENT2VLA_WORK}")
rmdir $A/stopped 2>/dev/null
export PYTHONUNBUFFERED=1
: > $A/job.log
setsid "${args[@]}" >> $A/job.log 2>&1 < /dev/null &
J=$!; echo $J > $A/job.pid; echo "$NAME" > $A/job.name
tail -n +1 -f --pid=$J $A/job.log &
T=$!; miss=0; fired=0
while kill -0 $J 2>/dev/null; do
  read -t 2 line; rc=$?
  if [ $rc -eq 0 ]; then miss=0
  else
    [ $rc -le 128 ] && sleep 1
    miss=$((miss+1))
    if [ "$DEADMAN" = 1 ] && [ $miss -ge 3 ] && [ $fired = 0 ]; then
      fired=1; echo "$(date +%H:%M:%S) DEADMAN: the console went away, stopping the run" >> $A/job.log; $A/stop.sh INT > /dev/null
    fi
  fi
done
wait $J; rc=$?; wait $T 2>/dev/null; rm -f $A/job.pid
echo "__EXIT__ $rc"
""".replace("__PRE__", PRE)

STOP = r"""#!/bin/bash
# usage: stop.sh INT|KILL   (written by the agent2vla console app)
A=$(cd "$(dirname "$0")" && pwd); P=$(cat $A/job.pid 2>/dev/null)
PAT='__PAT__'
alive() { [ -n "$P" ] && kill -0 "$P" 2>/dev/null; }
case "$1" in
KILL)
  alive && kill -KILL -- "-$P" 2>/dev/null
  pkill -KILL -u "$USER" -f "$PAT"; sleep 0.3
  if pgrep -u "$USER" -f "$PAT" > /dev/null; then echo "still running"; exit 1; fi
  echo killed;;
INT)
  if alive; then
    if mkdir $A/stopped 2>/dev/null; then kill -INT -- "-$P" && echo sent; else echo already; fi
  elif pgrep -u "$USER" -f "$PAT" > /dev/null; then pkill -INT -u "$USER" -f "$PAT"; echo sent
  else echo "nothing running"; fi;;
*) exit 2;;
esac
""".replace("__PAT__", PY_PAT.replace("|calib_table|calib_wrist|ctl", ""))

STATUS = r"""A=__APP__
P=$(cat $A/job.pid 2>/dev/null)
if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then echo "job=$(cat $A/job.name 2>/dev/null)"; else echo "job="; fi
echo "procs=$(pgrep -f '__PAT__' | xargs -r ps -o user= -o args= -p 2>/dev/null | cut -c1-90 | head -4 | tr '\n' ';')"
echo "load=$(cut -d' ' -f1 /proc/loadavg)"
echo "mem=$(free -m | awk 'NR==2{printf "%.1f/%.0f GB", $3/1024, $2/1024}')"
echo "temp=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)"
R=__WORK__/webcam/REC; N=$(date +%s); E=$(cat $R 2>/dev/null || echo 0)
echo "rec=$(( E > N ? E - N : 0 ))"
echo "stream=$(pgrep -u $USER -f 'stream.py __CAM__ __RWEB__' | head -1)"
echo "others=$(who | awk '{print $1}' | sort -u | grep -v "^$USER$" | tr '\n' ' ')"
""".replace("__APP__", APPDIR).replace("__WORK__", WORK).replace("__PAT__", PY_PAT).replace("__CAM__", WEBCAM).replace("__RWEB__", str(R_WEB))

START_STREAM = f"""{PRE}
pgrep -u $USER -f 'stream.py {WEBCAM} {R_WEB}' > /dev/null || {{ mkdir -p $AGENT2VLA_WORK/webcam; nohup python robot/stream.py {WEBCAM} {R_WEB} > $AGENT2VLA_WORK/webcam/stream.log 2>&1 < /dev/null & }}
"""

SNAP = f"""{PRE}
cd robot && python - > /dev/null 2>&1 <<'PY'
import time, cv2, numpy as np
from config import robot_cams, open_camera, WORK
ims = []
for n in ("top", "wrist"):
    c = open_camera(robot_cams()[n]); f = None; t0 = time.time()
    while time.time() - t0 < 4:
        ok, g = c.read()
        if ok: f = g
        if ok and time.time() - t0 > 1.2: break
    c.release()
    ims.append(cv2.resize(f, (640, 360)) if f is not None else np.zeros((360, 640, 3), np.uint8))
cv2.imwrite(str(WORK / "app" / "snap.jpg"), np.hstack(ims))
PY
cat $AGENT2VLA_WORK/app/snap.jpg
"""

# ---------------------------------------------------------------- shared state
lock = threading.RLock()
frames = {"web": {"jpg": None, "t": 0.0, "n": 0}, "robot": {"jpg": None, "t": 0.0, "n": 0}}
fcond = threading.Condition()
logbuf = collections.deque(maxlen=3000); logseq = [0]
S = {"conn": False, "conn_msg": "연결 중", "remote": {}, "job": None, "frozen": False, "result": None, "result_n": 0,
     "last_client": time.time() + 90, "snap_busy": False, "recst": None}
result_jpg = [None]


def log(text, kind="out"):
    with lock:
        logseq[0] += 1; logbuf.append((logseq[0], kind, text))


def note(text): log(time.strftime("%H:%M:%S ") + text, "app")


def put_frame(name, jpg):
    with fcond:
        f = frames[name]; f["jpg"], f["t"] = jpg, time.time(); f["n"] += 1; fcond.notify_all()


# ---------------------------------------------------------------- ssh
SSH_BASE = ["ssh", "-o", f"ControlPath={SOCK}", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=8"]
# SSH keys are the normal way in; askpass.sh (see askpass.example.sh) is only for password logins
ASK_ENV = ({**os.environ, "SSH_ASKPASS": str(CFG_DIR / "askpass.sh"), "SSH_ASKPASS_REQUIRE": "force", "DISPLAY": os.environ.get("DISPLAY", ":0")}
           if (CFG_DIR / "askpass.sh").exists() else None)


def rexec(script, timeout=8):
    """Run a bash script on the robot computer over the shared connection. Returns (rc, stdout bytes)."""
    try:
        p = subprocess.run(SSH_BASE + ["-o", "BatchMode=yes", TARGET, "bash -s"], input=script.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, b""


def master_alive():
    return subprocess.run(SSH_BASE + ["-O", "check", TARGET], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def upload_scripts():
    s = (f"mkdir -p {APPDIR} {RECDIR}\ncat > {APPDIR}/supervise.sh <<'EOF_A2V_SUP'\n{SUPERVISE}EOF_A2V_SUP\ncat > {APPDIR}/stop.sh <<'EOF_A2V_STOP'\n{STOP}EOF_A2V_STOP\n"
         f"chmod +x {APPDIR}/supervise.sh {APPDIR}/stop.sh\n{PRE} || exit 3\n[ -f robot/ctl.py ] || exit 4\necho ready\n")
    rc, out = rexec(s, 15)
    if rc == 4: note(f"로봇 컴퓨터의 {CODE}에 이 저장소가 없습니다 (config.json의 code)")
    return rc == 0 and b"ready" in out


def poll_status():
    rc, out = rexec(STATUS, 6)
    if rc != 0: return False
    d = dict(l.split("=", 1) for l in out.decode(errors="replace").splitlines() if "=" in l)
    try: d["temp"] = f"{int(d.get('temp') or 0) / 1000:.0f}"
    except ValueError: d["temp"] = "?"
    d["rec"] = int(d.get("rec") or 0)
    with lock: S["remote"] = d
    if WEBCAM and not d.get("stream"): rexec(START_STREAM, 10)
    j = S["job"]
    if d.get("job") and (j is None or not j["running"]): attach_job(d["job"])
    return True


def connection_loop():
    while True:
        try: os.unlink(SOCK)
        except OSError: pass
        with lock: S["conn"], S["conn_msg"] = False, "연결 중"
        m = subprocess.Popen(SSH_BASE + ["-M", "-N", "-o", "ControlPersist=no", "-o", "ServerAliveInterval=4", "-o", "ServerAliveCountMax=2",
                                         "-o", "NumberOfPasswordPrompts=1", "-L", f"127.0.0.1:{L_WEB}:127.0.0.1:{R_WEB}", "-R", f"127.0.0.1:{VIEW}:127.0.0.1:{VIEW}", TARGET],
                             env=ASK_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        ok = False; t0 = time.time()
        while time.time() - t0 < 15 and m.poll() is None:
            if master_alive(): ok = True; break
            time.sleep(0.4)
        if ok and upload_scripts():
            with lock: S["conn"], S["conn_msg"] = True, "연결됨"
            note(f"연결됨 ({TARGET})")
            fails = 0
            while m.poll() is None:
                fails = 0 if poll_status() else fails + 1
                if fails >= 3: break
                time.sleep(3)
            note("연결 끊김, 다시 연결합니다")
        else:
            err = ""
            try:
                m.terminate(); err = (m.communicate(timeout=3)[1] or b"").decode(errors="replace").strip().splitlines()[-1:]
            except Exception: pass
            with lock: S["conn_msg"] = "연결 실패: " + (err[0] if err else "응답 없음")
        if m.poll() is None: m.terminate()
        with lock: S["conn"] = False
        time.sleep(3)


# ---------------------------------------------------------------- cameras
def webcam_reader():
    while True:
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{L_WEB}/", timeout=8); buf = b""
            while True:
                chunk = r.read1(65536)
                if not chunk: break
                buf += chunk
                while True:
                    a = buf.find(b"\xff\xd8"); b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                    if b < 0: break
                    put_frame("web", buf[a:b + 2]); buf = buf[b + 2:]
        except Exception: pass
        time.sleep(1.5)


def recv_exact(c, n):
    b = b""
    while len(b) < n:
        d = c.recv(n - len(b))
        if not d: return None
        b += d
    return b


def robot_view_server():
    """rollout.py --view connects here (through the SSH reverse forward) and sends length-prefixed JPEGs."""
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", VIEW)); srv.listen(2)
    while True:
        c, _ = srv.accept()
        try:
            while True:
                h = recv_exact(c, 4)
                if h is None: break
                d = recv_exact(c, struct.unpack(">I", h)[0])
                if d is None: break
                put_frame("robot", d)
        except OSError: pass
        c.close()


# ---------------------------------------------------------------- jobs
def job_reader(j):
    p = j["proc"]
    for raw in p.stdout:
        line = raw.decode(errors="replace").rstrip("\n")
        if line.startswith("__EXIT__"):
            try: j["rc"] = int(line.split()[1])
            except (IndexError, ValueError): pass
            continue
        if re.search(r"Warning|WARNING|_warn|warnings\.warn|tree cache file", line): continue   # library noise, not about the run
        log(line)
    p.wait()
    with lock:
        j["running"] = False; j["ended"] = time.time()
        if j["rc"] is None: j["rc"] = -1
        if j["kind"] in ROBOT_KINDS and j["rc"] == 0 and not j["killed"]: S["frozen"] = False
    why = "강제 종료됨" if j["killed"] else ("완료" if j["rc"] == 0 else ("연결이 끊겨 결과를 모름" if j["rc"] == -1 else f"종료 코드 {j['rc']}"))
    note(f"[{j['name']}] 끝: {why}")
    if j["kind"] in ("rollout", "trials", "look") and not j["killed"]: fetch_result()


def job_heartbeat(j):
    p = j["proc"]
    while j["running"]:
        try: p.stdin.write(b"h\n"); p.stdin.flush()
        except (OSError, ValueError): return
        time.sleep(1)


def start_job(kind, name, args, deadman):
    cmd = f"{APPDIR}/supervise.sh " + shlex.join(["1" if deadman else "0", name] + args)   # APPDIR may hold $HOME: leave it unquoted
    p = subprocess.Popen(SSH_BASE + ["-o", "BatchMode=yes", TARGET, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    j = {"kind": kind, "name": name, "proc": p, "running": True, "started": time.time(), "ended": None, "rc": None, "stop_sent": False, "killed": False, "deadman": deadman}
    with lock: S["job"] = j
    note(f"[{name}] 시작" + ("" if deadman else " (자동 정지 꺼짐)"))
    threading.Thread(target=job_reader, args=(j,), daemon=True).start()
    threading.Thread(target=job_heartbeat, args=(j,), daemon=True).start()


def attach_job(name):
    """A run started earlier (before this app restarted) is still going on the robot computer: follow its log."""
    cmd = f"P=$(cat {APPDIR}/job.pid) && tail -n +1 -f --pid=$P {APPDIR}/job.log; echo __EXIT__ 0"
    p = subprocess.Popen(SSH_BASE + ["-o", "BatchMode=yes", TARGET, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    kind = name.split()[0] if name.split() and name.split()[0] in ROBOT_KINDS | {"merge"} else "rollout"
    j = {"kind": kind, "name": name + " (이어 보기)", "proc": p, "running": True, "started": time.time(), "ended": None, "rc": None, "stop_sent": False, "killed": False, "deadman": False}
    with lock: S["job"] = j
    note(f"실행 중인 작업을 찾아 이어서 봅니다: {name}")
    threading.Thread(target=job_reader, args=(j,), daemon=True).start()


def fetch_result():
    rc, out = rexec(f"D=$(ls -td {WORK}/rollouts/*/ 2>/dev/null | head -1); [ -f $D/final_top.jpg ] || exit 3; basename $D; cat $D/meta.json", 8)
    if rc != 0: return
    lines = out.decode(errors="replace").split("\n", 1)
    try: meta = json.loads(lines[1])
    except (IndexError, ValueError): meta = {}
    rc, img = rexec(f"cat {WORK}/rollouts/{shlex.quote(lines[0].strip())}/final_top.jpg", 10)
    if rc != 0 or not img.startswith(b"\xff\xd8"): return
    with lock:
        result_jpg[0] = img; S["result_n"] += 1
        S["result"] = {"tag": lines[0].strip(), "task": meta.get("task", ""), "stop": meta.get("stop", ""), "time": time.strftime("%H:%M:%S")}


def send_stop(mode):
    rc, out = rexec(f"{APPDIR}/stop.sh {mode}", 6)
    return rc, out.decode(errors="replace").strip()


TASK_RE = re.compile(r"^[A-Za-z0-9 ,.'\-]{3,200}$")


def api_run(q):
    kind = q.get("kind"); dm = bool(q.get("deadman", True))
    with lock: stale = bool(S["remote"].get("procs")) and not (S["job"] and S["job"]["running"])
    if stale and S["conn"]: poll_status()                      # a run that just ended may still be listed; look again
    with lock:
        j = S["job"]; rem = S["remote"]
        if not S["conn"]: return {"ok": False, "msg": "로봇 컴퓨터에 연결되어 있지 않습니다"}
        if j and j["running"]: return {"ok": False, "msg": "이미 실행 중인 작업이 있습니다"}
        if rem.get("procs"): return {"ok": False, "msg": "팔을 다른 프로그램이 쓰고 있습니다: " + rem["procs"]}
        if S["snap_busy"]: return {"ok": False, "msg": "사진을 찍는 중입니다. 잠시 뒤에 다시 누르세요"}
    if kind in ("rollout", "trials") and not POLICY: return {"ok": False, "msg": "config.json에 policy(체크포인트)를 적어 주세요"}
    tag = time.strftime("app_%m%d_%H%M%S"); view = ["--view", f"127.0.0.1:{VIEW}"]
    try: n = max(1, min(200, int(q.get("n", 1))))
    except (TypeError, ValueError): return {"ok": False, "msg": "횟수는 숫자여야 합니다"}
    if kind == "rollout":
        task = str(q.get("task", "")).strip()
        if not TASK_RE.match(task): return {"ok": False, "msg": "지시문은 영어 문장(문자, 숫자, 쉼표, 마침표)으로 3~200자여야 합니다"}
        try: secs = max(5, min(120, float(q.get("duration", 25))))
        except (TypeError, ValueError): return {"ok": False, "msg": "시간은 숫자여야 합니다"}
        start_job(kind, f"rollout: {task}", ["python", "-u", "robot/rollout.py", "--policy", "__POLICY__", "--task", task, "--duration", f"{secs:g}", "--tag", tag] + view, dm)
    elif kind == "trials":
        start_job(kind, f"trials x{n}", ["python", "-u", "robot/trials.py", "--policy", "__POLICY__", "--n", str(n), "--prefix", tag] + view, dm)
    elif kind == "collect":
        start_job(kind, f"collect x{n}", ["python", "-u", "robot/collect.py", "collect", str(n)], dm)
    elif kind == "merge":
        start_job(kind, "merge", ["python", "-u", "robot/merge_relabel.py"], False)
    elif kind == "rec":
        start_job(kind, "rec 녹화기", ["python", "-u", "claude/rec.py", "--view", f"127.0.0.1:{VIEW}"], dm)
    elif kind == "rec_merge":
        start_job("merge", "merge 녹화본 합치기", ["python", "-u", "claude/rec_merge.py"], False)
    elif kind == "look":
        start_job(kind, "look (HOME 사진 뒤 접기)", ["python", "-u", "robot/rollout.py", "--look", "__WORK__/snaps/app_look.jpg", "--tag", tag], dm)
    else:
        return {"ok": False, "msg": "모르는 명령"}
    return {"ok": True}


def api_stop(q):
    mode = "KILL" if q.get("mode") == "kill" else "INT"
    with lock: j = S["job"]
    rc, out = send_stop(mode)
    if rc != 0:
        note(f"정지 신호 전달 실패 ({mode}). 12 V 전원을 뽑으세요")
        return {"ok": False, "msg": "정지 신호가 로봇 컴퓨터에 전달되지 않았습니다. 팔의 12 V 전원을 뽑으세요."}
    with lock:
        if mode == "KILL":
            if j and j["running"]:
                j["killed"] = True
                if j["kind"] in ROBOT_KINDS: S["frozen"] = True
            elif "killed" in out and S["remote"].get("procs"): S["frozen"] = True
        elif j: j["stop_sent"] = True
    note("강제 정지: 프로그램을 즉시 종료했습니다. 팔은 그 자리에서 멈춰 힘을 주고 있습니다" if mode == "KILL" else f"정지 요청 ({out}): 팔이 HOME으로 돌아가 접힙니다")
    return {"ok": True, "msg": out}


def api_snap(q):
    with lock:
        j = S["job"]
        if not S["conn"]: return {"ok": False, "msg": "로봇 컴퓨터에 연결되어 있지 않습니다"}
        if (j and j["running"]) or S["remote"].get("procs"): return {"ok": False, "msg": "실행 중에는 로봇 카메라가 사용 중입니다"}
        if S["snap_busy"]: return {"ok": False, "msg": "이미 찍는 중입니다"}
        S["snap_busy"] = True
    try:
        rc, out = rexec(SNAP, 25); a = out.find(b"\xff\xd8")
        if rc != 0 or a < 0: return {"ok": False, "msg": "사진을 가져오지 못했습니다"}
        put_frame("robot", out[a:]); return {"ok": True}
    finally:
        with lock: S["snap_busy"] = False


def api_rec(q):
    try: m = max(0, min(120, int(q.get("minutes", 5))))
    except (TypeError, ValueError): m = 5
    rc, _ = rexec(f"mkdir -p {WORK}/webcam && echo $(( $(date +%s) + {m} * 60 )) > {WORK}/webcam/REC", 6)
    if rc == 0: note(f"웹캠 녹화 {m}분 시작 (로봇 컴퓨터의 {WORK}/webcam/ 에 저장)" if m else "웹캠 녹화 중지")
    poll_status()
    return {"ok": rc == 0, "msg": "" if rc == 0 else "로봇 컴퓨터에 전달하지 못했습니다"}


RC_OPS = {"status", "home", "pose", "path", "joint", "jog", "stop", "rec_start", "rec_stop", "snap", "fold"}
RC_WAIT = {"rec_stop": 240, "fold": 60, "home": 30, "pose": 30, "path": 40, "joint": 30}
rc_lock = threading.Lock(); rc_id = [int(time.time()) % 100000 * 100]


def api_rc(q):
    """One command to the recorder (claude/rec.py) through its cmd_app.json / out_app.json pair."""
    c = q.get("cmd") if isinstance(q.get("cmd"), dict) else {}
    op = c.get("op")
    if op not in RC_OPS: return {"ok": False, "msg": "모르는 명령"}
    with lock: j = S["job"]
    if not (j and j["running"] and j["kind"] == "rec"): return {"ok": False, "msg": "녹화기가 켜져 있지 않습니다"}
    if op == "rec_start":
        if not TASK_RE.match(str(c.get("task", "")).strip()): return {"ok": False, "msg": "지시문은 영어 문장(문자, 숫자, 쉼표, 마침표)으로 3~200자여야 합니다"}
        c = {**c, "source": "app"}
    wait = RC_WAIT.get(op, 8)
    with rc_lock:
        rc_id[0] += 1; cid = rc_id[0]; body = json.dumps({**c, "id": cid})
        script = (f"IO={RECDIR}/io; printf '%s' {shlex.quote(body)} > $IO/cmd_app.tmp && mv $IO/cmd_app.tmp $IO/cmd_app.json\n"
                  f"for i in $(seq {wait * 20}); do grep -q '\"id\": {cid}[,}}]' $IO/out_app.json 2>/dev/null && {{ cat $IO/out_app.json; exit 0; }}; sleep 0.05; done; exit 3\n")
        rc, out = rexec(script, wait + 6)
    if rc != 0: return {"ok": False, "msg": f"녹화기가 응답하지 않습니다 ({op})"}
    try: r = json.loads(out)
    except ValueError: return {"ok": False, "msg": "녹화기 응답을 읽지 못했습니다"}
    if "kept" in r and "session" in r:
        with lock: S["recst"] = {k: r.get(k) for k in ("session", "kept", "moving", "obs", "tip", "rec")}
    if op == "rec_stop" and r.get("ok"): note(f"녹화본 {'저장' if r.get('kept') else '버림'}: {r.get('episode')} · {r.get('secs')}초" + (f" · {r['why']}" if r.get("why") else "") + f" · 이번 세션 저장 {r.get('kept_total')}개")
    return {"ok": bool(r.get("ok")), "msg": r.get("err", ""), "res": r}


def rec_status_loop():
    while True:
        time.sleep(1)
        with lock: j = S["job"]; on = bool(j and j["running"] and j["kind"] == "rec" and S["conn"])
        d = None
        if on:
            rc, out = rexec(f"cat {RECDIR}/io/status.json 2>/dev/null", 4)
            try: d = json.loads(out) if rc == 0 else None
            except ValueError: d = None
            if d and time.time() - d.get("t", 0) > 5: d = None
        with lock:
            if d or not on: S["recst"] = d


def shutdown():
    note("앱을 종료합니다")
    if S["conn"]:
        if not S["remote"].get("rec"): rexec(f"pkill -u $USER -f 'stream.py {WEBCAM} {R_WEB}'", 5)
        subprocess.run(SSH_BASE + ["-O", "exit", TARGET], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os._exit(0)


def api_quit(q):
    with lock: j = S["job"]
    if j and j["running"]: return {"ok": False, "msg": "작업이 실행 중입니다. 먼저 정지하세요"}
    threading.Timer(0.3, shutdown).start(); return {"ok": True}


def idle_watch():
    """Quit by itself once the window has been closed for a while and nothing is running."""
    while True:
        time.sleep(5)
        with lock: j = S["job"]; idle = time.time() - S["last_client"]
        if idle > 60 and not (j and j["running"]): shutdown()


def state(after):
    with lock:
        j = S["job"]; now = time.time()
        jd = None if j is None else {k: j[k] for k in ("kind", "name", "running", "rc", "stop_sent", "killed", "deadman")} | {"secs": int((j["ended"] or now) - j["started"])}
        lines = [l for l in logbuf if l[0] > after]
        return {"conn": S["conn"], "conn_msg": S["conn_msg"], "remote": S["remote"], "job": jd, "frozen": S["frozen"], "result": S["result"], "result_n": S["result_n"],
                "web_live": now - frames["web"]["t"] < 2, "robot_age": now - frames["robot"]["t"] if frames["robot"]["jpg"] else None,
                "snap_busy": S["snap_busy"], "recst": S["recst"], "log": lines, "seq": logseq[0], "host": TARGET}


API = {"/api/rc": api_rc, "/api/run": api_run, "/api/stop": api_stop, "/api/snap": api_snap, "/api/rec": api_rec, "/api/quit": api_quit}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def send(self, code, body=b"", ctype="application/json", extra=()):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        for k, v in extra: self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path, _, qs = self.path.partition("?"); q = dict(p.split("=", 1) for p in qs.split("&") if "=" in p)
        if path == "/ping": return self.send(200, b"ok", "text/plain")
        if path == "/": return self.send(200, (HERE / "ui.html").read_bytes().replace(b"__TOKEN__", TOKEN.encode()), "text/html; charset=utf-8")
        if path.startswith("/frame/") and path[7:] in frames:
            f = frames[path[7:]]
            try: after = int(q.get("after", 0))
            except ValueError: after = 0
            with fcond:
                fcond.wait_for(lambda: f["n"] != after and f["jpg"] is not None, timeout=4)
                jpg, t, n = f["jpg"], f["t"], f["n"]
            if jpg is None or n == after: return self.send(204)
            return self.send(200, jpg, "image/jpeg", (("X-Seq", str(n)), ("X-Time", str(int(t * 1000)))))
        if path == "/result.jpg":
            return self.send(200, result_jpg[0], "image/jpeg") if result_jpg[0] else self.send(404)
        if path == "/api/state":
            with lock: S["last_client"] = time.time()
            try: after = int(q.get("after", 0))
            except ValueError: after = 0
            return self.send(200, json.dumps(state(after)).encode())
        self.send(404)

    def do_POST(self):
        if self.headers.get("X-Token") != TOKEN or self.path not in API: return self.send(403, b'{"ok":false,"msg":"forbidden"}')
        try: q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError: return self.send(400, b'{"ok":false,"msg":"bad request"}')
        try: r = API[self.path](q)
        except Exception as ex: r = {"ok": False, "msg": f"오류: {ex!r}"}
        self.send(200, json.dumps(r).encode())


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler); srv.daemon_threads = True
    for fn in (connection_loop, webcam_reader, robot_view_server, idle_watch, rec_status_loop): threading.Thread(target=fn, daemon=True).start()
    print(f"agent2vla console on http://127.0.0.1:{PORT}/", flush=True)
    srv.serve_forever()
