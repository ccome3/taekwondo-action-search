# 실행과 실험 재현

## 처음 보는 사람이 결과를 확인하는 순서

1. [GitHub 프로젝트 페이지](https://github.com/ccome3/taekwondo-action-search)에서 **Code → Download ZIP**을 선택하고 ZIP을 모두 푼다.
2. Python 3.12가 설치된 Windows에서 **`Setup_Windows.cmd`**를 한 번 실행한다. Python이 없다면 [Python 3.12 준비](WINDOWS_QUICKSTART.md#python-312-준비)를 먼저 따른다.
3. **`Evaluate_Model.cmd`**를 더블 클릭한다. 포함된 관절 자료를 확정 모델에 다시 입력해 테스트 영상 3개의 예측을 새로 계산한다. 원본 MP4는 필요하지 않다.
4. 계산 뒤 열리는 한국어 결과 화면에서 **시간 기준 정확도·Macro-F1 → 동작별 분류 성능 → 검색 성공/오인/놓침 → 영상별 결과** 순서로 확인한다.
5. 화면은 **`runs/evaluation_실행시각/summary.html`**에 저장된다. 다시 보려면 이 파일을 더블 클릭한다. 브라우저가 자동으로 열리지 않아도 같은 방법을 사용한다.

모델과 검색 설정은 `configs/final_model.json`에서 가져온다. 실행할 때마다 새 폴더를 만들어 이전 결과·모델·데이터 분할을 보존한다. 결과 화면은 현재 대표 모델 1개의 평가이며 보고서의 여러 seed 평균을 대신하지 않는다.

현재 대표 모델은 **R3, seed 2026**이다. 시간 정확도 약 **42.73%**, 시간 Macro-F1 **0.4386**, 검색 **TP 22 / FP 21 / FN 79**가 이 모델의 기존 테스트 재평가 결과이다. 세 seed 평균은 각각 **44.28 ± 3.27%**, **0.4525 ± 0.0422**이며 대표 모델 한 번의 결과와 구분한다. 기존 테스트는 이미 실패 분석에 사용했으므로 새로운 독립 홀드아웃 평가로 해석하지 않는다.

| 확인할 내용 | 열거나 실행할 파일 | 화면에서 확인할 것 |
|---|---|---|
| 현재 모델의 실제 평가 | `Evaluate_Model.cmd` | 정확도, Macro-F1, 동작별 성능, 검색 TP/FP/FN |
| 방금 만든 결과를 다시 보기 | `runs/evaluation_실행시각/summary.html` | 같은 평가 화면 |
| 원본 영상에서 동작 찾기 | `Open_Search.cmd` | 동작 선택 → 결과 클릭 → 해당 시각 재생; 영상 파일 필요 |
| 새로운 MP4 분석 | MP4를 `Analyze_Video.cmd` 위로 끌어 놓기 | 관절 추출 후 새 검색 결과; 직접 준비한 영상 필요 |

아래는 학습 과정과 실험 기록까지 다시 만드는 개발용 상세 절차이다. 프로그램을 처음 확인할 때는 위 실행 순서만 따라가면 된다.

## 개발용 상세: 포함 자료와 재현 범위

프로젝트 ZIP에는 원본 MP4가 들어 있지 않다. 키포인트, 정답 구간, 고정된 데이터 분할, 학습된 모델과 실제 실험 기록을 포함하므로 영상 없이도 추론과 지표 계산을 재실행할 수 있다. 영상 재생은 별도 데모 영상 묶음의 `data` 폴더를 프로젝트에 합친 뒤 가능하다. MP4는 `data/videos/playback/`에 있으며, 탐색 호환성을 위해 재인코딩 없이 인덱스를 정리한 재생본이다. 원본 키포인트·출처 해시와 재생본의 파일 해시를 혼동하지 않는다.

## 자료 구성

- `data/manifest.csv`, `data/annotations/segments.csv`: 최종 29개 원본(학습 19·검증 7·테스트 3)의 분할과 521개 검토 구간이다. 확정 구간은 364개이다.
- `data/raw_keypoints/`, `data/raw_keypoints_final/`, `data/raw_keypoints_revision/`: 최종 입력과 과거 실험 재현에 필요한 관절 파일이다. D01의 예비·초기·추가 구간 포함 추출본을 보존하므로 배포 NPZ는 31개이며 원본 수와 다르다.
- `experiments/revision/`: R1 라벨 정리, R2 추가 자료, R3 학습 증강의 입력·3개 seed 결과·모델 선택 근거와 기존 테스트 재평가를 보존한다.
- `experiments/final/`: 초기 F0·F1·F2 각각 3개 seed의 당시 고정 입력·학습·검증·테스트 기록이다. 현재 최종 모델 R3와 구분한다.
- `experiments/pilot/`: E0–E7의 개선 과정과 당시 입력·설정·결과를 보존한다. 최종 자료 추가와 라벨 수정 이전의 예비 실험이므로 최종 결과와 구분한다.
- `models/final_model.pt`, `configs/final_model.json`: 확정된 대표 모델과 검색 설정이다.
- `results/search/`: 대표 모델의 저장된 검색 결과이다. `Open_Search.cmd`는 이를 다시 읽으며 추론을 반복하지 않는다.

과거 JSON에 남은 절대 경로는 당시 실행 위치의 기록이다. 파일을 옮겼다는 이유로 고정 기록이나 체크포인트를 수정하지 않는다. 대응 경로는 `PORTABLE_PATH_MAP.json`에 정리했다. 실행 명령은 현재 프로젝트의 상대 경로를 사용한다.

## 현재 R1·R2·R3를 다시 학습하고 검증하기

프로젝트 루트에서 아래 명령을 실행한다. 제공된 관절 자료를 읽으므로 MP4는 필요하지 않다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_revision --stage verify
.venv\Scripts\python.exe -m scripts.reproduce_revision --stage all
```

`verify`는 입력·키포인트·분할·데이터셋 해시를 확인한다. `all`은 R1·R2·R3 각각 seed 42·2026·3407의 총 9회 학습과 검증을 실행하고 기존 기록과 비교한다. 기본 출력은 `runs/revision_reproduction/`이며 동결 기록과 최종 모델을 덮어쓰지 않는다. 이미 결과가 있으면 새로운 `--output` 폴더를 지정한다. R3만 다시 실행하려면 `--experiments R3`를 추가한다.

단계별 실행은 `--stage build`, `train`, `validate`로 나눌 수 있다. `build`로 생성한 데이터셋을 같은 출력 경로의 `train`이 읽고, `validate`가 그 학습 결과를 평가한다. R3는 R2와 같은 자료·모델·검색 설정에 **학습 중 좌우 반전 확률 0.5와 수직축 회전 ±15°**만 추가한다. 검증과 테스트에는 증강하지 않는다.

R1·R2·R3 전체 재학습의 검증 평균 지표가 원래 기록과 일치하는지 확인했으며 기록은 `reports/software_verification/revision_reproduction.json`에 있다. CPU·고정 패키지 환경에서 확인한 결과이고 다른 운영체제·패키지·GPU까지 비트 단위로 같음을 보장하지 않는다. 재현 실행에서는 테스트 자료를 모델 선택에 사용하지 않는다.

## 초기 F0·F1·F2와 예비 실험을 다시 실행하기

프로젝트 루트에서 실행한다. CPU·고정 패키지 버전을 기준으로 확인하며, 다른 운영체제·패키지·GPU의 부동소수점 차이까지 동일한 수치라고 보장하지 않는다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage verify
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage build
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage train
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage validate
```

기본 출력은 `runs/reproduction_final/`이다. 고정 입력과 NPZ의 SHA256을 확인하고, 다시 생성한 데이터 배열을 제출한 배열과 비교한다. 새 학습과 검증은 새 폴더에 저장하며 `experiments/final/`의 결과나 최종 사용 모델을 덮어쓰지 않는다. 이미 학습한 폴더에 다시 학습하려면 다른 `--output` 경로를 지정한다.

예비 개선 과정은 같은 방식으로 재현한다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase pilot --stage verify
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase pilot --stage all
```

E0·E1은 당시 전체 정답표를 입력으로 받았지만 `p2`는 학습·검증 행만 사용했다. 이후 E2–E6에서는 학습·검증 정답만 분리한 파일을 사용했다. 두 정답 파일과 원래 SHA256을 모두 보존한다. E7은 E6의 예측 확률을 유지하고 최소 검출 길이만 바꾸는 검색 후처리 실험이다. 예비 실험 재현도 테스트 키포인트를 읽지 않는다.

## 영상 없이 추론과 평가하기

다음 명령은 포함된 키포인트와 최종 모델로 태극 1장 검색 결과를 새로 만든다. 검색 설정은 최종 선택값을 사용한다.

```bat
.venv\Scripts\python.exe -m scripts.p4_predict --checkpoint models/final_model.pt --npz data/raw_keypoints/vZH6vd6SBrQ.npz --video data/videos/playback/vZH6vd6SBrQ.mp4 --video-id vZH6vd6SBrQ --confidence 0.5 --min-duration 0.75 --merge-gap 0 --device cpu --output results/reproduced/vZH6vd6SBrQ.json
```

현재 R3의 세 테스트를 한 번에 다시 추론·평가하려면 `Evaluate_Model.cmd` 또는 다음 명령을 사용한다. 검색 설정은 최종 설정 파일에서 가져온다.

```bat
.venv\Scripts\python.exe -m scripts.evaluate_model --no-open
```

초기 F0·F2 모델의 당시 평가를 다시 계산하려면 아래 명령을 사용한다. 과거 체크포인트를 새 `runs/reproduction_test/`에 복사하고 그 안에만 결과를 쓴다. 현재 최종 R3를 평가하는 명령과 구분하며 원래 `experiments/final/` 기록과 모델 선택은 변경하지 않는다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage test --allow-test
```

미표시·미확정 구간이 있으므로 전체 영상 길이 대비 정답을 표시한 시간과 판정 보류를 함께 보고한다. 학습·검증·테스트 자료를 합쳐 새 모델을 학습한 수치를 기존 제출 결과로 바꾸어 쓰지 않는다.

## 원본 영상 재추출

원본 MP4는 제공된 출처표를 참고하여 로컬 `data/videos/`에 마련한다. 강의의 단계별 코드는 `p1 → p1_2 → p2 → p3 → p4` 순서이다. 제공 키포인트를 쓰는 경우 `p1`을 다시 실행할 필요가 없다. 다른 MediaPipe 버전이나 해상도로 다시 추출하면 키포인트 SHA256이 달라질 수 있으므로 원래 고정 실험과 별도 결과로 기록한다.
