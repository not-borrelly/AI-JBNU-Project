# Shell functions for driving the arm through robot/ctl.py. Usage: . claude/ctl.sh
#   cmd '<json>' [timeout_s]   send one command and print the reply
#   rcmd '<json>' [timeout_s]  the same for claude/rec.py (ctl.py plus recording)
#   get PATH                   copy a file under ROBOT_WORK (e.g. ctl/a_top.jpg) to this computer
# ROBOT_SSH=user@host if the arm is on another computer; ROBOT_WORK is AGENT2VLA_WORK there.

S=${CLAUDE_CTL_TMP:-$HOME/.cache/agent2vla/claude}; mkdir -p "$S"   # local scratch: command ids, copied pictures
W=${ROBOT_WORK:-'$HOME/lerobot-work'}                                # expanded on the robot computer
if [ -n "$ROBOT_SSH" ]; then
  CP=$S/ssh.sock                                                      # one SSH connection, reused by every call
  ssh -O check -o ControlPath="$CP" "$ROBOT_SSH" 2>/dev/null || ssh -fNM -o ControlPath="$CP" -o ControlPersist=60m "$ROBOT_SSH"
  r(){ ssh -o ControlPath="$CP" -o BatchMode=yes -o ConnectTimeout=8 "$ROBOT_SSH" "$@"; }
else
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
gripval(){ python3 -c "import sys,json;print(json.load(sys.stdin)['obs']['gripper'])"; }   # cmd ... | gripval
