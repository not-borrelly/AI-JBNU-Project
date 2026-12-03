# Agent2VLA

SO-101 팔로 큐브를 지시한 칸에 옮기는 SmolVLA 학습 코드. 학습 데이터는 Claude가 짠 수집 스크립트(`robot/collect.py`)로 모았다.

가중치, 데이터, 보정값은 올리지 않았으니 자기 환경에서 보정부터 하면 된다.

- `robot/` 수집, 보정, 모델 실행
- `claude/` Claude가 팔을 직접 움직일 때 쓰는 스크립트와 녹화기
- `train/` SmolVLA 학습
- `console/` 내 PC에서 띄우는 제어, 녹화 화면

## Claude가 팔을 움직이는 방법

팔 쪽 컴퓨터에 `robot/ctl.py`를 띄워 두고, Claude가 SSH로 `ctl/cmd.json`에 명령을 쓰면 `ctl.py`가 실행하고 결과를 `ctl/out.json`에 남긴다. 명령은 `pose`(손끝 좌표), `joint`, `snap`(사진), `fold` 네 개다. Claude는 사진을 보고 다음 자세만 정하고, 역기구학과 보간은 `ctl.py`가 맡는다.

이렇게 하면 동작마다 Claude를 불러야 해서 느리다. 그래서 Claude가 직접 움직여 보면서 알아낸 절차를 `collect.py`로 짰다. 위 카메라로 큐브 찾기, 손목 카메라로 위치 맞추기, 집기, 놓기, 확인까지 스크립트가 혼자 돌면서 녹화한다. 학습한 SmolVLA는 카메라 영상과 지시문만 보고 움직인다.

`claude/rec.py`는 `ctl.py`에 녹화를 붙인 것이다. 시트를 바꿨더니 스크립트가 안 맞아서, Claude가 직접 조작한 걸 그대로 학습 데이터로 쓰려고 만들었다.

## 설치

```
pip install "lerobot[smolvla,feetech]==0.6.1" trimesh
```

학습 서버는 `train/`에서 `uv sync`. 작업 폴더는 기본 `~/lerobot-work`이고 `AGENT2VLA_WORK`로 바꿀 수 있다. 포트나 팔 id가 다르면 `robot/config.py`를 본다.

## 세팅

`robot/sheet_a4.pdf`를 100 %로 뽑아서 부채꼴 중심이 어깨 회전축에 오게 놓는다. 회전축은 시트 아래 변에서 90.8 mm 아래, 왼쪽 변에서 144.3 mm 오른쪽이다. 큐브는 빨간 면이 위로 오게.

```
lerobot-calibrate --robot.type=so101_follower --robot.port=<포트> --robot.id=my_follower
python robot/calib_table.py      # 위 카메라와 로봇 좌표
python robot/calib_wrist.py      # 손목 카메라 방향
python robot/collect.py calib    # 집는 위치
python robot/collect.py check    # 다 맞는지 확인
```

카메라 번호가 0, 1이 아니면 `$AGENT2VLA_WORK/robot_cams.json`에 `{"top": ..., "wrist": ...}`로 적어 둔다.

## 수집, 학습, 실행

```
python robot/collect.py collect 20
python robot/merge_relabel.py
cd train && mkdir -p logs && STEPS=20000 SAVE=5000 sbatch --account=<계정> --time=02:30:00 smolvla_train.sbatch
python robot/rollout.py --policy <체크포인트> --task "Put the cube on the yellow region."
python robot/trials.py --policy <체크포인트> --n 10
```

`merge_relabel.py`가 만든 `$AGENT2VLA_WORK/collect/merged/so101_cube_regions_v1`을 학습 서버의 `train/data/`로 옮겨서 학습한다. Slurm이 없으면 sbatch 파일 안의 `lerobot-train` 명령만 돌려도 된다.

## 직접 제어

팔 쪽에서 `python robot/ctl.py`를 띄운다. 녹화도 하려면 `python claude/rec.py --session demo1`. Claude 쪽에서는

```
export ROBOT_SSH=<user>@<host>
. claude/ctl.sh
cmd '{"op": "snap", "tag": "a"}'; get ctl/a_top.jpg
cmd '{"op": "pose", "xyz": [220, 20, 80], "roll": 0, "grip": 50, "secs": 2}'
cmd '{"op": "fold"}'
```

`rec.py`에는 `rcmd`로 보낸다. 명령 목록은 `rec.py`, 설정은 `ctl.sh` 맨 위 주석에 있다.

## 콘솔 앱

`console/app.py`는 내 PC에서 띄우는 웹 화면이다. 로봇 컴퓨터에 SSH 연결을 하나 잡아 두고 웹캠과 로봇 카메라 두 대를 보여 주면서, 모델 실행, 연속 시험, 수집, 정지 버튼을 한곳에 모아 놨다. 강제 정지(Esc)는 팔을 그 자리에 세우고, "정지하고 접기"는 HOME으로 돌아가 접는다. 실행 중에 앱이나 네트워크가 끊기면 로봇 쪽에서 알아서 멈춘다.

녹화 패널은 `claude/rec.py`를 켜고 버튼이나 키보드로 팔을 움직이면서 에피소드를 녹화한다. W/S 앞뒤, A/D 좌우, R/F 위아래, Q/E 손목 회전, G/H 집게, Space는 멈춤이다. 녹화 시작, 저장, 버리기도 여기서 한다.

표준 라이브러리만 쓴다.

```
mkdir -p ~/.config/agent2vla
cp console/config.example.json ~/.config/agent2vla/config.json   # host, user, code, env, policy 고치기
console/launch.sh
```

로봇 컴퓨터에도 이 저장소가 `code` 경로에 있어야 한다. 웹캠을 쓰려면 `webcam`에 장치 경로(`/dev/video0` 같은)를 적는다. SSH 키 대신 비밀번호로 들어가야 하면 `console/askpass.example.sh`를 본다.

## 주의

Ctrl+C를 누르면 팔을 접고 끝난다. 이상하면 12 V 전원부터 뽑는다. 팔은 한 번에 프로그램 하나만 잡을 수 있다.

URDF는 [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0).
