# Agent2VLA

SO-101 팔이 A4 시트 위의 큐브를 지시한 칸(1 파랑, 2 초록, 3 노랑)으로 옮기도록 SmolVLA를 파인튜닝하는 코드다. 학습 데이터는 Claude가 짠 수집 스크립트가 사람 없이 모은다.

가중치, 데이터, 실험 결과, 장비별 보정값은 올리지 않았다. 자기 팔과 책상에서 보정부터 다시 하면 된다.

## Claude가 팔을 움직이는 방식

팔이 연결된 컴퓨터에서 `robot/ctl.py`를 켜 두면 `$AGENT2VLA_WORK/ctl/cmd.json`에 명령이 들어오기를 기다렸다가 실행하고, 결과를 `ctl/out.json`에 쓴다. Claude Code는 노트북에서 SSH로 접속해 이 두 파일을 쓰고 읽는다.

명령은 네 개다. `pose`는 손끝을 로봇 좌표 (x, y, z) mm로 보낸다. 집게는 아래를 향하고, 손목 회전(`roll`)과 집게 벌림(`grip`)도 같이 준다. `joint`는 관절 각도를 직접 준다. `snap`은 위 카메라와 손목 카메라 사진을 저장하고, `fold`는 팔을 접고 끝낸다. Claude는 사진을 보고 다음 목표 자세를 하나 정해 보낼 뿐이고, 역기구학(`robot/kin.py`)과 50 Hz 보간은 `ctl.py`가 한다. 역기구학 오차가 5 mm를 넘거나 기울기가 10°를 넘는 자세는 거부한다.

이 방식으로도 큐브는 옮겨지지만 느리고, 동작마다 모델을 불러야 한다. 그래서 직접 제어로 알아낸 절차를 Claude가 `robot/collect.py`로 옮겨 적었다. 이 스크립트를 돌릴 때는 Claude를 부르지 않는다. 에피소드 하나는 이렇게 진행된다.

1. 위 카메라에서 큐브의 빨간 면을 찾고(`robot/cube.py`), 호모그래피로 로봇 좌표(mm)로 바꾼다. 시트 위치는 네 모서리의 ArUco 마커로 구한다(`robot/paper_pose.py`).
2. 큐브가 없는 칸 하나를 골라 "Move the cube to region N."을 지시문으로 붙인다.
3. 큐브 위 60 mm, 40 mm로 내려간다. 손목은 큐브 모서리 방향에 맞춘다.
4. 손목 카메라에서 큐브가 기준점에 올 때까지 위치와 회전을 최대 7번 고친다.
5. 집은 뒤 집게 값으로 잡혔는지 본다.
6. 목표 칸 안의 아무 지점에 놓고 HOME 자세로 돌아간다.
7. 위 카메라로 목표 칸에 들어갔는지 확인하고, 맞을 때만 저장한다.

움직이는 동안 관절 6개 값, 명령값, 두 카메라 영상(640×360)을 30 fps로 LeRobot 데이터셋에 기록한다. 명령값과 측정값이 크게 어긋나면 어딘가에 부딪힌 것으로 보고 멈춘다.

학습한 SmolVLA(`robot/rollout.py`)는 영상 두 장, 관절값, 영어 지시문만 받아 초당 30번 다음 관절 목표를 낸다. 이때도 Claude는 쓰지 않는다.

시트가 바뀌어 스크립트가 맞지 않으면 `claude/rec.py`를 쓴다. `ctl.py`와 같은 명령을 받으면서 30 fps로 녹화하기 때문에, Claude가 사진을 보며 판단한 동작이 그대로 학습 데이터가 된다. 명령 사이에 Claude가 생각하는 시간은 녹화에서 잘라낸다. `path`, `jog`, `home`, `rec_start`, `rec_stop`, `status` 명령이 더 있다.

`rec.py`의 답에는 측정한 관절값이 들어간다. 집게가 큐브에 막혀 멈춘 값을 봐야 잡았는지 알 수 있어서다. `claude/helper.py`는 사진에서 큐브 찾기, 손목 각도 고르기, 손목 카메라 정렬량 계산을 해 주는 도구로, 팔은 움직이지 않는다.

## 설치

```
pip install "lerobot[smolvla,feetech]==0.6.1" trimesh
```

학습 서버에서는 `cd train && uv sync`로 같은 환경을 만든다.

보정값과 데이터는 `AGENT2VLA_WORK`(기본 `~/lerobot-work`)에 쌓인다. 팔 포트가 `/dev/ttyACM0`이 아니면 `AGENT2VLA_FOLLOWER_PORT`를, `lerobot-calibrate`에서 `my_follower`가 아닌 id를 썼다면 `AGENT2VLA_FOLLOWER_ID`를 바꾼다.

## 처음 세팅

SO-101 팔로워 팔, 책상을 위에서 보는 카메라, 손목 카메라, 3 cm 큐브, `robot/sheet_a4.pdf`를 100 %로 인쇄한 시트가 있어야 한다. 큐브는 빨간 면이 위로 오게 놓는다.

1. `lerobot-calibrate --robot.type=so101_follower --robot.port=<포트> --robot.id=my_follower`
2. 두 카메라의 번호나 장치 경로를 `$AGENT2VLA_WORK/robot_cams.json`에 `{"top": ..., "wrist": ...}`로 적는다. 파일이 없으면 0, 1을 쓴다.
3. 시트는 부채꼴 중심이 어깨 회전축에 오게 놓는다. 회전축은 시트 아래 변에서 90.8 mm 아래, 왼쪽 변에서 144.3 mm 오른쪽이다.
4. `python robot/calib_table.py`로 위 카메라와 로봇 좌표를 맞춘다.
5. 큐브를 놓고 `python robot/calib_wrist.py`로 손목 카메라 방향을 잰다.
6. 큐브를 놓고 `python robot/collect.py calib`로 집는 위치를 잡는다.

`python robot/collect.py check`를 돌리면 시트와 큐브가 보이는지, 칸 끝까지 팔이 닿는지 확인할 수 있다.

## 수집과 학습

```
python robot/collect.py collect 20     # 20번 옮기며 녹화, 5개마다 저장
python robot/merge_relabel.py          # 합치고 지시문을 6가지 문장(숫자, 색, 둘 다)으로 바꿈
```

합친 데이터는 `$AGENT2VLA_WORK/collect/merged/so101_cube_regions_v1`에 생긴다. 학습 서버의 `train/data/`로 옮긴 뒤 학습한다.

```
cd train && mkdir -p logs
STEPS=20000 SAVE=5000 sbatch --account=<계정> --time=02:30:00 smolvla_train.sbatch
```

Slurm이 없으면 `smolvla_train.sbatch` 안의 `lerobot-train` 명령을 그대로 돌리면 된다.

## 학습한 모델 돌리기

```
python robot/rollout.py --policy <체크포인트> --task "Put the cube on the yellow region."
python robot/trials.py --policy <체크포인트> --n 10
```

`trials.py`는 매번 큐브가 없는 칸으로 옮기라고 지시하고 성공 여부를 남긴다. 다른 컴퓨터에서 화면을 보려면 그쪽에서 `python robot/viewer.py 9877`을 켜고, 실행할 때 `--view <host>:9877`을 붙인다. 팔 없이 체크포인트 출력만 확인할 때는 `robot/policy_dryrun.py`를 쓴다.

## Claude로 직접 제어하기

팔이 연결된 컴퓨터에서 `python robot/ctl.py`를 켠다. 녹화까지 하려면 `python claude/rec.py --session demo1`을 켠다. Claude가 쓰는 셸에서는 이렇게 한다.

```
export ROBOT_SSH=<user>@<로봇 컴퓨터>     # 같은 컴퓨터면 생략
. claude/ctl.sh
cmd '{"op": "snap", "tag": "a"}'
get ctl/a_top.jpg                         # 사진을 이 컴퓨터로 가져옴
hp '{"op": "top", "img": "ctl/a_top.jpg"}'
cmd '{"op": "pose", "xyz": [220, 20, 80], "roll": 0, "grip": 50, "secs": 2}'
cmd '{"op": "fold"}'
```

`rec.py`에는 `cmd` 대신 `rcmd`를 쓰고, 사진은 `recorder/io/`에 저장된다. `rcmd '{"op": "rec_start", "task": "Move the cube to region 2.", "source": "claude"}'`로 녹화를 시작하고 `rcmd '{"op": "rec_stop", "keep": true}'`로 끝낸다. 모은 에피소드는 `python claude/rec_merge.py --out <이름>`으로 합친다. 경로나 가상환경이 기본값과 다르면 `claude/ctl.sh` 맨 위의 `ROBOT_WORK`, `ROBOT_CODE`, `ROBOT_ENV` 설명을 본다.

## 멈추기

실행 중인 터미널에서 Ctrl+C를 한 번 누르고 팔이 접힐 때까지 기다린다. 급하면 팔의 12 V 전원을 뽑는다. 네트워크가 끊기면 소프트웨어로는 멈출 수 없다. 팔은 한 번에 한 프로그램만 쓸 수 있어서, 다른 프로그램이 쓰고 있으면 "The robot is in use"가 나온다.

URDF는 [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)(Apache-2.0)에서 가져왔다.
