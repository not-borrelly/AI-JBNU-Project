# Shell functions Claude uses to drive the arm through robot/ctl.py or claude/rec.py. Source this file:
#   . claude/ctl.sh
#
#   cmd  '<json>' [timeout_s]   send one command to robot/ctl.py, wait, print the reply (non-zero exit if not ok)
#   rcmd '<json>' [timeout_s]   the same for claude/rec.py (the recorder)
#   get  PATH                   copy a file under ROBOT_WORK (e.g. ctl/a_top.jpg) from the robot computer into $S
#   hp   '<json>'               run claude/helper.py there (vision and kinematics only, it never moves the arm);
#                               an "img" path relative to ROBOT_WORK is fine, e.g. {"op": "top", "img": "ctl/a_top.jpg"}
#
# Commands are JSON without the id, e.g.  cmd '{"op": "pose", "xyz": [220, 20, 80], "roll": 0, "grip": 50, "secs": 2}'
# Pictures from {"op": "snap", "tag": "a"} are saved as ctl/a_top.jpg and ctl/a_wrist.jpg (recorder/io/ for rec.py).
#
# Settings (environment variables):
#   ROBOT_SSH   user@host of the computer the arm and cameras are plugged into; empty = this computer
#   ROBOT_WORK  AGENT2VLA_WORK on that computer (default $HOME/lerobot-work, same as robot/config.py)
#   ROBOT_CODE  this repository on that computer (default: this checkout when local, $HOME/AI-JBNU-Project over SSH)
#   ROBOT_ENV   command that activates the Python environment there, e.g. "source ~/lerobot/.venv/bin/activate"

S=${CLAUDE_CTL_TMP:-$HOME/.cache/agent2vla/claude}; mkdir -p "$S"   # local scratch: command ids, copied pictures
W=${ROBOT_WORK:-'$HOME/lerobot-work'}                                # expanded on the robot computer
if [ -n "$ROBOT_SSH" ]; then
  C=${ROBOT_CODE:-'$HOME/AI-JBNU-Project'}
  CP=$S/ssh.sock                                                      # one SSH connection, reused by every call
  ssh -O check -o ControlPath="$CP" "$ROBOT_SSH" 2>/dev/null || ssh -fNM -o ControlPath="$CP" -o ControlPersist=60m "$ROBOT_SSH"
  r(){ ssh -o ControlPath="$CP" -o BatchMode=yes -o ConnectTimeout=8 "$ROBOT_SSH" "$@"; }
else
  C=${ROBOT_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
  r(){ bash -c "$*"; }
fi
[ -f "$S/nid" ] || echo $(( $(date +%s) % 100000 * 10 )) > "$S/nid"

_send(){ # _send DIR '<json without id>' TIMEOUT_S: write DIR/cmd.json, wait for the reply with the same id in DIR/out.json
  local D=$1 NID=$(( $(cat "$S/nid") + 1 )); echo $NID > "$S/nid"
  r "mkdir -p $D && cat > $D/cmd.tmp && mv $D/cmd.tmp $D/cmd.json" <<< "{\"id\": $NID, ${2#\{}"
  r "for i in \$(seq $(( $3 * 20 ))); do grep -q '\"id\": $NID[,}]' $D/out.json 2>/dev/null && { cat $D/out.json; echo; grep -q '\"ok\": true' $D/out.json; exit; }; sleep 0.05; done; echo 'TIMEOUT id $NID'; exit 1"
}
get(){ r "cat $W/$1" > "$S/$(basename "$1")" && echo "$S/$(basename "$1")"; }
cmd(){ _send "$W/ctl" "$1" "${2:-25}"; }
rcmd(){ _send "$W/recorder/io" "$1" "${2:-30}"; }
hp(){ r "${ROBOT_ENV:+$ROBOT_ENV >/dev/null && }AGENT2VLA_WORK=$W python $C/claude/helper.py $(printf %q "$1") 2>/dev/null"; }
gripval(){ python3 -c "import sys,json;print(json.load(sys.stdin)['obs']['gripper'])"; }   # cmd ... | gripval
