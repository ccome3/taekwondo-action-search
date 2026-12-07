# 실행 및 재현

설치는 [README](../README.md#설치와-평가)를 따른다. 아래 Windows 명령은 프로젝트 폴더에서 실행하며 `.venv`가 설치되어 있어야 한다. Linux에서는 `.venv/bin/python`으로 바꾼다.

## 최종 모델 평가

```bat
.venv\Scripts\python.exe -m scripts.evaluate_model
```

포함된 테스트 키포인트 세 개에서 다시 추론하고 정답과 비교한다. 영상 파일은 필요하지 않다. 새 결과는 `runs/evaluation_실행시각/`에 저장되며 `summary.html`에서 시간 정확도, Macro-F1, 혼동행렬, 동작별 검색 결과를 확인한다. 예상값은 대표 seed 2026 기준 정확도 42.73%, Macro-F1 0.4386이다. 저장된 검색 JSON만 읽어 표시하는 작업과 구분된다.

## 최종 모델 재학습

```bat
.venv\Scripts\python.exe -m scripts.reproduce_revision --experiments R3 --stage all
```

원본 키포인트·라벨·설정을 확인한 뒤 학습 데이터를 재생성하고, 세 seed로 학습·검증한다. `--stage verify`, `build`, `train`, `validate`로 나누어 실행할 수도 있다. 새 출력 위치는 `--output runs/my_reproduction`으로 지정한다. 같은 출력 폴더에서 이미 끝난 학습을 덮어쓰지 않으므로 반복 실행 시 새 경로를 사용한다.

- 입력: `experiments/revision/R3/inputs/`, `data/raw_keypoints*`.
- 설정: `experiments/revision/R3/experiment_plan.json`.
- 출력: `runs/revision_reproduction/R3/`의 데이터, 모델, 학습 이력, 검증 결과.
- 학습·검증 과정에는 테스트 자료를 사용하지 않는다.
- 기본 장치는 CPU이며, 장치·패키지 버전 차이로 수치가 조금 달라질 수 있다.

## 강의 단계별 실행

제공 키포인트에서 시작하는 순서는 **p1_2 → p2 → p3 → p4**이다. 원본 영상에서 새로 관절을 추출할 경우에만 p1을 먼저 실행한다. 아래는 최종 전처리와 증강 설정으로 각 단계를 실행하는 예이다.

```bat
.venv\Scripts\python.exe -m scripts.p1_2_post_processing --manifest data/manifest.csv --config configs/preprocessing_final.json --output data/processed --write-manifest data/manifest_processed.csv
.venv\Scripts\python.exe -m scripts.p2_create_dataset --manifest data/manifest_processed.csv --annotations data/annotations/segments.csv --config configs/preprocessing_final.json --output data/rebuilt_final
.venv\Scripts\python.exe -m scripts.p3_train_mlp --dataset data/rebuilt_final/dataset.npz --config configs/train_mlp_augmented.json --output runs/manual_training --device cpu
```

p1_2는 시각을 유지하며 짧은 결측을 보간한다. p2는 원본 좌표를 바탕으로 같은 전처리를 적용하고 라벨 순도·품질 조건을 검사한다. p3는 검증 점수로 체크포인트를 선택한다. 생성되는 `data/processed`, `data/rebuilt_final`, `runs`는 실행 결과이므로 저장소에 포함하지 않는다.

p4는 선택한 모델로 시간별 예측과 검색 구간을 만든다. 다음은 포함된 최종 모델의 예이며, 재학습 모델을 사용하려면 `--checkpoint`를 해당 `best.pt`로 바꾼다.

```bat
.venv\Scripts\python.exe -m scripts.p4_predict --checkpoint models/final_model.pt --npz data/raw_keypoints/vZH6vd6SBrQ.npz --video data/videos/playback/vZH6vd6SBrQ.mp4 --video-id vZH6vd6SBrQ --confidence 0.5 --min-duration 0.75 --merge-gap 0 --device cpu --output results/reproduced/vZH6vd6SBrQ.json
```

`--video`는 재생할 영상 경로이다. 모델 추론에는 NPZ를 사용하므로 MP4 없이도 예측 JSON을 만들 수 있다. `Open_Search.cmd` 화면은 `results/search/`의 JSON을 읽는다.

## 기준선과 개선 실험

| 실험 묶음 | 내용 |
|---|---|
| pilot | E0–E7: 손실·정규화·가시성·평활화·CNN·관절 품질·검색 길이 비교 |
| final | F0–F2: 확장 데이터에서 기준선과 개선 조건을 세 seed로 비교 |
| revision | R1–R3: 라벨 정제, 자료 추가, 학습 증강 비교 |

```bat
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase pilot --stage all
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage all
.venv\Scripts\python.exe -m scripts.reproduce_revision --stage all
```

각 실험에 보존한 분할·라벨·설정을 사용한다. 과거와 현재의 키포인트 추출 범위를 구분하기 위해 D01 영상의 이전 추출본도 포함되어 있으며, 총 31개 키포인트 파일은 29개 원본에 대응한다. 재현용 데이터 배열은 실행할 때 생성한다.

## 기존 테스트 영상 재생

[최종 출처표](SOURCES_FINAL.csv)의 아래 세 테스트 원본과 같은 MP4를 별도로 준비한다. 시간 이동이 정답 구간과 맞으려면 영상 앞뒤를 자르거나 속도를 바꾸지 않아야 한다.

| 영상 | 저장할 경로 |
|---|---|
| [태극 1장](https://www.youtube.com/watch?v=vZH6vd6SBrQ) | `data/videos/playback/vZH6vd6SBrQ.mp4` |
| [태극 2장](https://www.youtube.com/watch?v=tM6GrevREyg) | `data/videos/playback/tM6GrevREyg.mp4` |
| [태극 3장](https://www.youtube.com/watch?v=EFH6m9XeJeY) | `data/videos/playback/EFH6m9XeJeY.mp4` |

`Open_Search.cmd`를 실행하고 동작을 선택한 뒤 검색 결과를 누르면 해당 시각으로 이동한다. MP4가 없으면 검색 결과 목록은 표시되지만 영상은 재생되지 않는다.

일부 분할 MP4에서 브라우저의 시간 이동이 맞지 않을 경우, FFmpeg가 설치된 환경에서 컨테이너를 정리할 수 있다. 아래 명령은 영상 스트림을 재인코딩하지 않는다.

```bat
ffmpeg -i "input.mp4" -map 0:v:0 -c copy -movflags +faststart "playback.mp4"
```

## 새로운 영상 분석

MP4 하나를 `Analyze_Video.cmd` 위로 끌어 놓거나 다음과 같이 실행한다.

```bat
.venv\Scripts\python.exe -m scripts.analyze_video "D:\videos\taekwondo.mp4"
```

원본 시각에 맞춰 관절을 추출하고 최종 모델로 예측한 뒤 검색 화면을 연다. 이후에는 `Open_Search.cmd`로 다시 열 수 있다. 프로젝트 밖의 영상은 `data/videos/imported/`에 복사하므로 영상 크기만큼의 여유 공간이 필요하다.

영상과 분석 결과는 로컬에 저장된다. 기본 주소는 `http://127.0.0.1:8000`이며, 포트가 사용 중이면 기존 실행 창을 종료하거나 `Open_Search.cmd --port 8001`을 실행한다. 한 명의 주시연자 기준이므로 다중 인물·심한 가림·화면 전환이 잦은 영상에서는 오검출과 판정 보류가 늘 수 있다.
