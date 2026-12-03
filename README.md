# Agent2VLA

SmolVLA on an SO-101 arm, trained on demos recorded by a script that Claude wrote.

### Install

```
pip install "lerobot[smolvla,feetech]==0.6.1" trimesh
```

### Calibration

```
lerobot-calibrate --robot.type=so101_follower --robot.port=PORT --robot.id=my_follower
python robot/calib.py
```

### Usage

```
python robot/ctl.py                  # Claude drives the arm
python robot/collect.py collect 20   # record demos
python robot/merge_relabel.py
DATA=~/lerobot-work/collect/merged/so101_cube_regions_v1 bash train/train.sh
python robot/rollout.py --policy CKPT --task "Move the cube to region 2."
```

### Console

```
mkdir -p ~/.config/agent2vla && cp console/config.example.json ~/.config/agent2vla/config.json
console/launch.sh
```

### Layout

```
asset/sheet_a4.pdf     work sheet, print at 100 %
claude/ctl.sh          shell functions Claude uses to send commands to ctl.py or rec.py
claude/rec.py          ctl.py plus recording
claude/rec_merge.py    merge recorded episodes
console/               local web app for control and recording
robot/
  ctl.py               direct control server
  collect.py           collection script
  merge_relabel.py     merge demos, vary instructions
  rollout.py           run the trained policy
  calib.py             top camera calibration
  stream.py            webcam stream for the console
  common/              shared modules
train/
  train.sh             fine-tune SmolVLA
```

URDF from https://github.com/TheRobotStudio/SO-ARM100 (Apache-2.0)
