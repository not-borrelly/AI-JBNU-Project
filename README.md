# Agent2VLA

에이전트 AI(Claude)가 작성한 로봇 제어 스크립트로 학습 데이터를 자동 수집하고, 그 데이터로 오픈소스 VLA인 SmolVLA를 파인튜닝하는 코드입니다.
로봇은 SO-101 팔이고, 과제는 A4 시트 위의 큐브를 지시문이 말하는 칸(1, 2, 3 = 파랑, 초록, 노랑)으로 옮기기입니다.

이 저장소에는 재현에 필요한 코드만 있습니다. 학습한 가중치, 수집한 데이터, 실험 결과, 장비별 보정값은 넣지 않았습니다.
아래 순서대로 자신의 팔과 책상에서 보정하고, 수집하고, 학습하면 됩니다.

## Claude가 로봇을 제어하는 방법

Claude는 모터를 직접 다루지 않습니다. 팔 옆의 Python 프로그램이 모터와 카메라를 맡고, Claude는 그 프로그램에 **명령 파일**을 보내거나 그 프로그램 자체를 **코드로 작성**합니다.
단계는 세 가지입니다.

### 1단계: 직접 제어 (Claude가 판단, `robot/ctl.py`)

```
 Claude (Claude Code) ── SSH ──▶ 로봇 컴퓨터 (팔, 카메라 2대 USB 연결)
   │  cmd.json: {"op": "pose", "xyz": [x, y, z], "roll": r, "grip": g}
   ▼
 robot/ctl.py ── 역기구학 + 50 Hz 보간 ──▶ SO-101
   │  out.json: 측정한 관절값, 손끝 좌표, 오류
   │  snap: 위 카메라·손목 카메라 사진
   ▼
 Claude가 사진과 수치를 보고 다음 명령을 정함 (반복)
```

- Claude Code는 노트북에서 실행되고, 팔과 카메라가 USB로 연결된 로봇 컴퓨터에 SSH로 접속합니다.
- 로봇 컴퓨터에서는 `robot/ctl.py`가 명령 서버로 돕니다. `$AGENT2VLA_WORK/ctl/cmd.json`에 명령이 생기면 실행하고, 결과를 `ctl/out.json`에 씁니다.
- 명령은 4가지입니다.

  | 명령 | 내용 |
  |---|---|
  | `pose` | 손끝을 로봇 좌표 (x, y, z) mm로 보냅니다. 집게는 아래를 향합니다. 손목 회전(`roll`)과 집게(`grip`)도 정합니다. 역기구학 오차가 5 mm, 기울기가 10°를 넘으면 거부합니다 |
  | `joint` | 관절 각도를 직접 지정합니다 |
  | `snap` | 위 카메라와 손목 카메라 사진을 저장합니다. Claude는 이 사진을 직접 보고 다음 명령을 정합니다 |
  | `fold` | 팔을 접고 서버를 끝냅니다 |

- Claude는 몇 초에 한 번 목표 자세 하나를 보낼 뿐입니다. 그 사이의 매끄러운 움직임(코사인 보간, 50 Hz)과 역기구학(`robot/kin.py`, URDF 기반)은 `ctl.py`가 계산합니다.
- Claude가 실제로 쓰는 셸 함수는 `claude/ctl.sh`에 있습니다(`cmd`, `get`, `hp`).
- 사진 보기, 명령, 사진 보기를 반복하므로 느리고, 동작마다 모델을 호출해야 합니다. 이 단계에서 Claude는 큐브를 찾는 법, 카메라 좌표를 로봇 좌표로 바꾸는 법, 손목 카메라로 위치를 맞추는 법, 집기 성공을 확인하는 법을 알아냅니다.

### 2단계: 스크립트 수집 (Claude가 쓴 코드가 판단, `robot/collect.py`)

1단계에서 Claude가 하던 판단을 Claude가 코드로 옮긴 것이 `robot/collect.py`입니다. **코드는 Claude가 작성했고, 실행에는 Claude가 필요 없습니다.**
에피소드 하나의 흐름은 다음과 같습니다.

1. 위 카메라에서 큐브의 빨간 면을 색으로 찾습니다(`robot/cube.py`). 호모그래피로 화면 좌표를 로봇 좌표(mm)로 바꾸고, 시트의 ArUco 마커 4개로 시트 위치를 구합니다(`robot/paper_pose.py`).
2. 큐브가 놓인 칸이 아닌 칸 하나를 무작위 목표로 고르고, 지시문 "Move the cube to region N."을 붙입니다.
3. 역기구학으로 큐브 위 60 mm, 40 mm로 내려갑니다. 손목 회전은 큐브 모서리 방향에 맞춥니다.
4. 손목 카메라로 큐브가 화면의 기준점에 오도록 위치와 회전을 최대 7번 고칩니다(`align`).
5. 내려가 집고, 집게 값으로 집혔는지 확인합니다.
6. 목표 칸 안의 무작위 지점으로 옮겨 놓고 HOME 자세로 돌아갑니다.
7. 위 카메라로 큐브가 목표 칸에 있는지 확인해, 맞을 때만 에피소드를 저장합니다.

움직이는 동안 관절 6개 값, 명령값, 두 카메라 영상(640×360)을 30 fps로 LeRobot 데이터셋에 기록합니다.
명령과 측정 관절값이 크게 어긋나면 접촉으로 보고 멈추고, 몸통과 거치대 쪽 금지 구역은 역기구학 단계에서 거부합니다.

### 3단계: 학습한 VLA가 실행 (`robot/rollout.py`)

수집한 데이터로 SmolVLA를 파인튜닝하면, 팔은 카메라 영상 2장, 관절값, 영어 지시문만 보고 초당 30번 다음 관절 목표를 냅니다.
이 단계에는 Claude도 스크립트의 규칙도 없습니다. 한 번에 5° 넘게 움직이지 않도록 제한하고, 작업 영역을 벗어나거나 접촉이 감지되면 멈춥니다.

### 확장: 직접 제어를 그대로 녹화 (`claude/rec.py`)

시트나 물체가 바뀌어 기존 스크립트가 맞지 않을 때를 위한 도구입니다. `claude/rec.py`는 `ctl.py`와 같은 명령을 받으면서 30 fps로 녹화하므로, Claude가 사진을 보며 직접 판단한 시연이 그대로 학습 데이터가 됩니다.

- 추가 명령: `path`(경유점을 멈추지 않고 통과), `jog`(조금씩 움직이기), `home`, `rec_start {task, source}`, `rec_stop {keep, note}`, `status`
- 명령 사이에 멈춰 있는 시간(Claude가 생각하는 시간)은 녹화에서 잘라냅니다.
- 답에는 **측정한** 관절값이 들어갑니다. 집게가 큐브에 막혀 멈춘 값으로 집기 성공을 판단하기 때문입니다.
- `claude/helper.py`는 Claude를 돕는 계산 도구입니다. 팔을 움직이지 않습니다. 위 카메라 사진에서 큐브 면 찾기(`top`), 손목 각도 후보(`plan`), 집는 점에 맞는 손끝 목표(`box`), 손목 카메라 정렬 보정량(`wrist`)을 계산합니다.

## 준비물

- SO-101 팔(팔로워), 카메라 2대: 거치대에서 책상을 내려다보는 위 카메라, 손목 카메라
- 큐브 3 cm, 빨간 면이 위
- `robot/sheet_a4.pdf`를 배율 100 %로 인쇄한 시트 (`robot/scene_a4_v3.py`로 다시 만들 수 있음)
- 학습용 GPU (`train/smolvla_train.sbatch`는 Slurm 기준)

## 설치

```bash
pip install "lerobot[smolvla,feetech]==0.6.1" trimesh
```

학습 서버는 `train/pyproject.toml`, `train/uv.lock`으로 같은 환경을 만들 수 있습니다(`cd train && uv sync`).

환경 변수(기본값은 `robot/config.py`):

| 변수 | 뜻 | 기본값 |
|---|---|---|
| `AGENT2VLA_WORK` | 보정값, 데이터, 결과가 쌓이는 폴더 | `~/lerobot-work` |
| `AGENT2VLA_FOLLOWER_PORT` | 팔로워 팔의 시리얼 포트 | `/dev/ttyACM0` |
| `AGENT2VLA_FOLLOWER_ID` | `lerobot-calibrate`에 쓴 id | `my_follower` |

## 처음 세팅

1. 팔 캘리브레이션: `lerobot-calibrate --robot.type=so101_follower --robot.port=<포트> --robot.id=my_follower`
   역기구학의 기준 자세는 이 결과에서 자동으로 계산됩니다.
2. 카메라: 두 카메라의 번호나 장치 경로를 `$AGENT2VLA_WORK/robot_cams.json`에 `{"top": ..., "wrist": ...}`로 적습니다. 없으면 `robot/robot_cams.json`(0, 1)을 씁니다.
3. 시트: 부채꼴 중심이 어깨 회전축에 오게 놓습니다. 회전축은 시트 아래 변에서 90.8 mm 아래, 왼쪽 변에서 144.3 mm 오른쪽입니다.
4. 위 카메라와 로봇 좌표 맞추기: `python robot/calib_table.py` → `$AGENT2VLA_WORK/homography.json`
5. 손목 카메라 방향: 큐브를 빨간 면이 위로 오게 놓고 `python robot/calib_wrist.py` → `wrist_cam.json`
6. 집는 위치: 큐브를 놓고 `python robot/collect.py calib` → `collect/cube_calib.json`

`python robot/collect.py check`로 시트와 큐브가 보이는지, 칸 모서리까지 닿는지 확인할 수 있습니다.

## 실행

### 데이터 수집과 학습

```bash
python robot/collect.py collect 20      # 큐브를 다른 칸으로 옮기기 20번, 5개마다 저장
python robot/merge_relabel.py           # 합치고 지시문을 숫자, 색, 둘 다 섞은 6가지 표현으로 바꿈
```

합친 데이터는 `$AGENT2VLA_WORK/collect/merged/so101_cube_regions_v1`에 생깁니다. 이 폴더를 학습 서버의 `train/data/`로 옮기고 학습합니다.

```bash
cd train && mkdir -p logs
STEPS=20000 SAVE=5000 sbatch --account=<계정> --time=02:30:00 smolvla_train.sbatch
```

Slurm이 없으면 `smolvla_train.sbatch` 안의 `lerobot-train` 명령을 그대로 실행하면 됩니다.

### 학습한 모델 실행과 평가

```bash
python robot/rollout.py --policy <체크포인트 폴더> --task "Put the cube on the yellow region."
python robot/trials.py  --policy <체크포인트 폴더> --n 10        # 매번 다른 칸을 지시하고 성공을 셈
python robot/viewer.py 9877                                      # 다른 컴퓨터에서 화면 보기; 실행 쪽에 --view <host>:9877
```

`robot/policy_dryrun.py`는 팔 없이 사진 두 장으로 체크포인트의 출력을 확인합니다.

### Claude 직접 제어

로봇 컴퓨터에서 명령 서버를 켭니다.

```bash
python robot/ctl.py                       # 직접 제어만
python claude/rec.py --session demo1      # 직접 제어 + 녹화
```

Claude가 쓰는 셸에서:

```bash
export ROBOT_SSH=<user>@<로봇 컴퓨터>        # 같은 컴퓨터면 비워 둠. ROBOT_WORK, ROBOT_CODE, ROBOT_ENV는 claude/ctl.sh 참고
. claude/ctl.sh
cmd '{"op": "snap", "tag": "a"}'                  # 로봇 컴퓨터의 $AGENT2VLA_WORK/ctl/a_top.jpg, a_wrist.jpg
get ctl/a_top.jpg                                 # 이 컴퓨터로 복사 → Claude가 사진을 열어 봄
hp  '{"op": "top", "img": "ctl/a_top.jpg"}'       # 큐브 면의 로봇 좌표와 칸 번호
cmd '{"op": "pose", "xyz": [220, 20, 80], "roll": 0, "grip": 50, "secs": 2}'
cmd '{"op": "fold"}'
```

녹화기는 `rcmd`로 보내고, 사진은 `recorder/io/`에 저장됩니다. `rcmd '{"op": "rec_start", "task": "Move the cube to region 2.", "source": "claude"}'`로 시작하고, 동작 명령을 보낸 뒤 `rcmd '{"op": "rec_stop", "keep": true}'`로 끝냅니다.
녹화본은 `python claude/rec_merge.py --out <이름> [--with <기존 데이터셋>]`으로 합쳐 학습에 씁니다.

### 멈추기

- 실행 중인 터미널에서 Ctrl+C를 한 번 누르고, 팔이 돌아와 접힐 때까지 기다립니다.
- 위험하면 팔의 12 V 전원을 뽑습니다. 소프트웨어 정지는 네트워크가 끊기면 듣지 않습니다.
- 팔은 한 번에 한 프로그램만 쓸 수 있습니다(`robot_lock`). 다른 프로그램이 쓰는 중이면 "The robot is in use"가 나옵니다.

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `robot/collect.py` | Claude가 작성한 수집 스크립트 (모드: `collect`, `calib`, `check`, `home`) |
| `robot/ctl.py` | Claude 직접 제어용 명령 서버 |
| `robot/rollout.py`, `trials.py`, `viewer.py`, `policy_dryrun.py` | 학습한 SmolVLA 실행, 반복 평가, 원격 화면, 팔 없이 시험 |
| `robot/kin.py`, `so101.urdf` | 순·역기구학 |
| `robot/cube.py`, `paper_pose.py` | 큐브 검출, 시트 마커 검출 |
| `robot/calib_table.py`, `calib_wrist.py` | 위 카메라와 손목 카메라 보정 |
| `robot/merge_relabel.py` | 수집 데이터 합치기, 지시문 바꾸기 |
| `robot/scene_a4_v3.py`, `sheet_a4.pdf` | 시트 생성 스크립트와 인쇄용 PDF |
| `robot/selfcol.py`, `sim_stand.py` | 자기 충돌, 거치대 금지 구역 확인용 그림 |
| `robot/config.py`, `robot_cams.json` | 공통 설정 |
| `claude/ctl.sh` | Claude가 쓰는 셸 함수 |
| `claude/helper.py` | Claude용 비전, 역기구학 계산 도구 |
| `claude/rec.py`, `rec_merge.py` | 직접 제어 녹화기, 녹화본 합치기 |
| `train/` | SmolVLA 파인튜닝 작업과 학습 환경 |

## 출처

- SmolVLA, LeRobot: https://github.com/huggingface/lerobot
- SO-101 URDF: https://github.com/TheRobotStudio/SO-ARM100 (Apache-2.0)
