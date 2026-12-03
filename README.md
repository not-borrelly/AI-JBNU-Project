# Agent2VLA

SmolVLA on an SO-101 arm, trained on demos recorded by a script that Claude wrote.

### Install

```
pip install "lerobot[smolvla,feetech]==0.6.1" trimesh
```

### Calibration

Print `asset/sheet_a4.pdf` at 100 % and put the centre of the fan on the shoulder pan axis (90.8 mm below the bottom edge, 144.3 mm right of the left edge). Then run once:

```
lerobot-calibrate --robot.type=so101_follower --robot.port=PORT --robot.id=my_follower
python robot/calib.py
```

If the cameras are not 0 (top) and 1 (wrist), write `{"top": ..., "wrist": ...}` to `~/lerobot-work/robot_cams.json`.

### Usage

```
python robot/ctl.py                  # Claude drives the arm
python robot/collect.py collect 20   # record demos
python robot/merge_relabel.py
DATA=~/lerobot-work/collect/merged/so101_cube_regions_v1 bash train/train.sh
python robot/rollout.py --policy CKPT --task "Move the cube to region 2."
```

`~/lerobot-work` is the default `AGENT2VLA_WORK`. CKPT is `train/outputs/<run>/checkpoints/last/pretrained_model`.

### Console

```
mkdir -p ~/.config/agent2vla
cp console/config.example.json ~/.config/agent2vla/config.json   # host, user, code, env, policy
console/launch.sh
```

A local web app that keeps one SSH connection to the robot computer, which needs its own checkout of this repository (`code` in the config). It shows the webcam and robot cameras, runs collection, merge and the policy, and stops a run: Esc freezes the arm in place, the other stop button folds it. The recording panel starts `claude/rec.py` and records episodes while you jog the arm with the keyboard (W/S/A/D/R/F move, Q/E wrist, G/H gripper).

### Layout

```
asset/sheet_a4.pdf     work sheet, print at 100 %
claude/ctl.sh          shell functions Claude uses to send commands to ctl.py or rec.py
claude/rec.py          ctl.py plus 30 fps recording
claude/rec_merge.py    merge recorded episodes into one dataset
console/               local web app: cameras, run and stop, recording panel
robot/
  ctl.py               direct control server
  collect.py           collection script
  merge_relabel.py     merge demos, vary instructions
  rollout.py           run the trained policy
  calib.py             top camera calibration
  stream.py            webcam stream for the console
  common/              shared modules
    config.py          ports, folders, cameras
    kin.py, so101.urdf kinematics
    cube.py            cube detection
    paper_pose.py      sheet marker detection
    robot_cams.json    default camera indices
train/
  train.sh             fine-tune SmolVLA
  pyproject.toml, uv.lock
```

URDF from https://github.com/TheRobotStudio/SO-ARM100 (Apache-2.0)
