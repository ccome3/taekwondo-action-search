# 태권도 동작 검색

긴 태권도 영상에서 **막기·차기·지르기** 구간을 찾고, 검색 결과를 누르면 해당 시각으로 이동한다. 대기·이동 등은 기타로 분류하며 관절 검출이나 모델 신뢰도가 부족하면 판정 보류로 표시한다.

프로젝트 저장소: [ccome3/taekwondo-action-search](https://github.com/ccome3/taekwondo-action-search)

이 패키지는 실제 공개 영상으로 만든 **키포인트·정답 구간·최종 모델·실험 기록·테스트 검색 결과**를 포함한다. 원본 MP4와 보고서 PPTX/PDF는 별도 파일이다.

## 먼저 실행하기

**결과 확인은 영상 파일 없이 가능하다.**

1. 이 GitHub 페이지의 **Code → Download ZIP**을 누른 뒤, ZIP을 새 폴더에 모두 해제한다.
2. Python 3.12가 설치된 Windows에서 **`Setup_Windows.cmd`를 한 번 실행**한다. Python이 없다면 먼저 [Python 3.12 준비](docs/WINDOWS_QUICKSTART.md#python-312-준비)를 따른다. 설치에는 인터넷 연결이 필요하다.
3. **`Evaluate_Model.cmd`를 더블 클릭**한다. 포함된 테스트 관절 자료 3개를 최종 모델에 다시 입력하고 정답과 비교한다.
4. 계산이 끝나면 브라우저에 한국어 결과 화면이 열린다. **시간 기준 정확도·Macro-F1, 동작별 정밀도·재현율, 검색에 성공하거나 놓친 구간 수**를 확인한다.
5. 나중에 같은 결과를 보려면 **`runs/evaluation_실행시각/summary.html`**을 더블 클릭한다. 브라우저가 자동으로 열리지 않을 때도 이 파일을 열면 된다.

| 하고 싶은 일 | 실행할 파일 | 필요한 자료 |
|---|---|---|
| 최종 모델을 직접 테스트하고 성능 확인 | `Evaluate_Model.cmd` | ZIP에 포함되어 있다. MP4는 필요 없다. |
| 저장된 검색 결과를 원본 영상에서 재생 | `Open_Search.cmd` | 해당 원본 영상 또는 별도 재생용 영상 묶음 |
| 새로운 영상에서 동작 검색 | MP4를 `Analyze_Video.cmd` 위로 끌어 놓기 | 본인이 준비한 MP4 |

평가는 매번 새 폴더에 저장하며 기존 모델이나 실험 기록을 덮어쓰지 않는다. 화면에 나오는 값은 **현재 대표 모델 1개**의 결과이므로 아래의 3개 seed 평균과 구분한다. 모델과 검색 설정은 `configs/final_model.json`에서 읽는다.

영상 검색을 보려면 별도 `Taekwondo_Demo_Videos.zip`의 `data` 폴더를 프로젝트의 `data` 폴더와 합친다. `data/videos/playback/`에 테스트 MP4 세 개가 있어야 한다. 이후 `Open_Search.cmd`를 실행하여 막기·차기·지르기를 검색하고 결과를 누르면 해당 시각으로 이동한다. 이 기능은 저장된 검색 결과를 열며 모델 추론이나 관절 추출을 반복하지 않는다. 새 MP4는 `Analyze_Video.cmd` 위로 끌어 놓으면 관절 추출과 검색을 마친 뒤 브라우저가 열린다.

기본 주소는 `http://127.0.0.1:8000`이다. 자세한 순서는 [Windows 실행 안내](docs/WINDOWS_QUICKSTART.md), 녹화 순서는 [데모 녹화 안내](docs/DEMO_RECORDING.md)를 따른다. 영상 없이도 포함된 키포인트로 추론과 평가를 재실행할 수 있다.

## 데이터와 최종 결과

최종 자료는 **학습 19개·검증 7개·테스트 3개 원본**, 총 29개이다. 521개 검토 구간 중 확정된 364개 구간을 학습·평가에 사용한다. 같은 원본의 앞뒤 구간·재업로드·후처리본을 독립 원본으로 세지 않는다. 원본 수와 시연자 수는 다르며 확인되지 않은 시연자는 보수적인 출처 그룹으로 묶었다. 자세한 구성과 한계는 [데이터셋 문서](docs/DATASET.md)에 있다.

최종 모델은 검증으로 선택한 **R3 MLP, seed 2026**이다. 입력은 30fps의 15프레임(0.5초), stride 15, 99차원 관절 좌표이다. 구조는 `Flatten → Linear(1485,128) → ReLU → Linear(128,64) → ReLU → Linear(64,4)`이며 매개변수는 **198,724개**이다. 몸통 크기 정규화, 균형 손실, 가시성 0.3, 양어깨·양골반 필수 및 핵심 12관절 중 10개 이상 유효 조건을 사용한다. 검색 설정은 신뢰도 0.5, 최소 길이 0.75초, 병합 간격 0초이다.

차기 구간을 다시 검토하여 잘못 포함된 정지·준비 장면을 정리한 R1, 두 원본과 기존 D01의 정상 속도 차기 네 회를 추가한 R2, 같은 자료에 학습 중 좌우 반전 확률 0.5와 수직축 회전 ±15°를 적용한 R3를 비교했다. 검증·테스트에는 증강을 적용하지 않았다. 최종 학습 입력은 735개 창이며 차기 108개, 막기 101개, 지르기 181개, 기타 345개이다. 이전 F2의 오류가 확인된 학습 라벨과 당시 결과는 수정하지 않고 실험 기록으로 보존했다.

**아래 R3 수치는 기존 테스트 재평가이다.** 이전 실패 분석에서 이미 확인한 세 영상을 같은 정답 시간 **258.007초**에서 다시 평가했으므로 새로운 독립 홀드아웃 성능으로 해석하지 않는다. seed 42·2026·3407의 평균 ± 표준편차(`ddof=0`)이며 판정 보류도 운영 분류 지표에 반영한다.

| 조건 | 시간 가중 운영 정확도 | 시간 가중 운영 Macro-F1 | 구간 검색 F1 |
|---|---:|---:|---:|
| F0: 제공 MLP 기준선 | 16.05 ± 0.95% | 0.1725 ± 0.0175 | 0.0501 ± 0.0316 |
| F2: 수정 전 조건 | 43.25 ± 2.63% | 0.4314 ± 0.0332 | 0.2888 ± 0.0151 |
| R3: 최종 조건, 기존 테스트 재평가 | 44.28 ± 3.27% | 0.4525 ± 0.0422 | 0.3496 ± 0.0428 |

R1·R2·R3의 검증 시간 Macro-F1 평균은 각각 0.5701, 0.5663, **0.6156**이었다. 이 비교로 R3와 대표 seed 2026을 확정한 뒤 기존 테스트를 재평가했다. 기존 테스트에서 더 높은 값을 보인 seed 42로 교체하지 않았다. 초기 F0·F1·F2는 이전 버전의 고정 실험이다. 창 길이와 관절 유효 창 수가 다르므로 비교에는 같은 정답 시간 구간의 시간 가중 지표를 사용한다. 검색은 IoU 0.5 이상인 같은 클래스의 구간을 일대일 대응한다.

차기 시간 F1 평균은 F2 **0.3415 → R3 0.4189**, 차기 검색 F1 평균은 **0.2523 → 0.3673**으로 개선되었지만 관절 보류와 막기 혼동은 남아 있다. `Evaluate_Model.cmd`에서 확인하는 대표 R3 seed 2026의 값은 시간 정확도 **42.73%**, 시간 Macro-F1 **0.4386**, 검색 **TP 22 / FP 21 / FN 79**이다. 이는 위 표의 3개 seed 평균과 다르다.

최종 비교는 `experiments/revision/R3_vs_F2_existing_test.json`, 선택 근거는 `experiments/revision/revision_selection_protocol.json`과 `revision_selection_freeze.json`에 있다. 초기 결과는 `experiments/final/test_comparison.json`에 보존했다.

연속 품새의 빠른 연결 동작과 막기/지르기 혼동이 남아 있다. 테스트 세 개가 같은 시리즈에 속하므로 다양한 시연자·환경 전체의 성능으로 일반화하지 않는다. **두 사람을 각각 추적하는 기능은 구현하지 않았다.** 여러 사람이 겹치는 영상은 단일 주시연자 추출이 불안정할 수 있다.

## 실행 환경

실제 학습·추론·코드 검증은 **Linux CPU, Python 3.12.16, PyTorch 2.15.0+cpu**에서 수행했다. 버전은 `reports/environment_actual.json`에 있다. Windows 11 Pro에서 `Setup_Windows.cmd → Evaluate_Model.cmd` 설치·평가 흐름이 정상 실행됨을 사용자가 확인했다(2026-12-08). 자동 검사와 학습은 Linux CPU에서 수행했으며, NVIDIA GPU 가속과 새 MP4 분석의 Windows 실행은 별도 확인 대상이다.

`Setup_Windows.cmd`는 프로젝트 안에 CPU용 `.venv`를 설치한다. 수동 설치는 다음과 같다.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

CUDA를 사용하려면 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에 따라 호환 패키지를 설치하고 `torch.cuda.is_available()`로 실제 가용성을 확인한다.

## 파일 구성

| 경로 | 내용 |
|---|---|
| `taekwondo/`, `scripts/`, `web/` | 추출·후처리·학습·평가·검색 화면 코드 |
| `data/manifest.csv` | 출처·시연자 그룹·분할·상대 파일 경로 |
| `data/annotations/segments.csv` | 원본 초 단위 `[start_sec,end_sec)` 구간과 검토 상태 |
| `data/raw_keypoints/`, `data/raw_keypoints_final/`, `data/raw_keypoints_revision/` | 원본 시각·결측·신뢰도를 보존한 관절 자료와 수정 단계의 추가 추출본 |
| `models/final_model.pt`, `configs/final_model.json` | 확정 모델과 SHA256·전처리·검색 설정 |
| `results/search/` | 대표 모델의 실제 테스트 검색 결과 |
| `Evaluate_Model.cmd`, `scripts/evaluate_model.py` | 포함된 자료로 대표 모델을 다시 추론하고 한국어 평가 화면 생성 |
| `runs/evaluation_실행시각/` | 직접 실행해 새로 만든 평가 화면·수치·영상별 예측 |
| `experiments/pilot/` | E0–E7의 진단·변경·결과·해석과 예비 데이터 |
| `experiments/final/` | 초기 F0–F2 각 3개 seed, 당시 고정 입력과 검증·테스트 기록 |
| `experiments/revision/` | R1–R3 각 3개 seed, 차기 재검토·추가 자료·증강·최종 선택·기존 테스트 재평가 |

D01의 예비·초기 F2·추가 구간 포함 추출본을 함께 보존하므로 배포 키포인트 파일은 31개지만 고유 원본은 29개이다. 현재 실행은 최종 manifest가 지정한 파일을 사용하고, 과거 실험 재현은 해당 실험에 보존한 manifest를 사용한다. 제외 자료와 출처는 `docs/SOURCES_FINAL.csv`, `docs/SOURCES_EXCLUDED.csv`에 있다.

## 강의 p1 → p1_2 → p2 → p3 → p4

새로 관절을 추출할 원본 MP4는 로컬 `data/videos/`에 둔다. 별도 데모 ZIP의 `data/videos/playback/` 파일은 탐색 호환성을 위해 재인코딩 없이 MP4 인덱스를 정리한 재생본이다. 최종 키포인트와 출처 해시는 원본 기준으로 유지한다. 제공 키포인트를 쓸 때는 p1을 반복할 필요가 없다.

| 단계 | 코드 | 하는 일 |
|---|---|---|
| p1 | `scripts/p1_create_raw_keypoints.py` | 영상에서 시각을 보존하며 관절 추출 |
| p1_2 | `scripts/p1_2_post_processing.py` | 짧은 결측 보간 등 후처리 |
| p2 | `scripts/p2_create_dataset.py` | 구간 라벨과 관절 자료로 학습 창 구성 |
| p3 | `scripts/p3_train_mlp.py` | 학습·검증 자료로 모델 학습 |
| p4 | `scripts/p4_predict.py` | 시간별 예측과 검색 구간 생성 |

최종 R3를 같은 조건으로 재학습하려면 아래의 `scripts.reproduce_revision` 명령을 사용한다. 이 실행기는 해당 실험에 보존한 입력·설정을 사용하여 p2·p3와 검증 평가를 이어서 실행한다.

p1은 검출 실패 프레임을 삭제하지 않는다. MediaPipe 내부 smoothing은 끄고 최대 너비 640px로 추출한다. 자동 컷은 휴리스틱이므로 검토가 필요하다. p2는 기본적으로 학습·검증 자료만 읽고 미표시 구간을 기타로 채우지 않는다. 후처리 NPZ의 `raw_positions`에 최초 좌표를 보존하여 반복 처리·임계값 변경 후에도 학습과 추론에 같은 특징을 생성한다. 긴 결측과 컷은 보간하지 않는다.

학습은 30 epoch, batch 16, Adam, 학습률 0.001이다. seed별 체크포인트는 검증 Macro-F1, 동률이면 검증 loss로 고른다. 대표 모델은 별도의 시간 가중 검증 지표로 선택했다. 균형 손실·정규화·가시성·smoothing·시간 CNN·관절 품질 조건·검색 길이를 비교했으며 채택하지 않은 실험도 보존했다.

최종 모델과 포함된 NPZ로 영상 없이 추론할 수 있다. 세 테스트를 한 번에 확인하려면 `Evaluate_Model.cmd`를 사용하고, 아래는 한 영상의 p4 결과만 만드는 명령이다.

```bat
.venv\Scripts\python.exe -m scripts.p4_predict --checkpoint models/final_model.pt --npz data/raw_keypoints/vZH6vd6SBrQ.npz --video data/videos/playback/vZH6vd6SBrQ.mp4 --video-id vZH6vd6SBrQ --confidence 0.5 --min-duration 0.75 --merge-gap 0 --device cpu --output results/reproduced/vZH6vd6SBrQ.json
```

## 고정 실험과 평가 재현

Setup을 마친 뒤 프로젝트 폴더의 탐색기 주소창에 `cmd`를 입력해 명령 프롬프트를 연다. 아래 명령은 설치된 가상환경의 Python을 직접 사용하므로 별도 활성화는 필요하지 않다.

현재 최종 R3의 입력 확인과 전체 재학습·검증은 다음 순서이다. 새 결과는 `runs/revision_reproduction/`에 저장하고 원래 `experiments/` 기록과 최종 모델은 덮어쓰지 않는다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_revision --experiments R3 --stage verify
.venv\Scripts\python.exe -m scripts.reproduce_revision --experiments R3 --stage all
```

R1·R2·R3 전체 9회 학습을 다시 실행하려면 `--experiments R3`를 생략한다. 각 단계만 실행하는 `--stage build`, `train`, `validate`도 지원한다. 이 재현은 학습·검증만 읽으며 기존 테스트 재평가는 `Evaluate_Model.cmd`로 별도 실행한다.

초기 F0·F1·F2와 예비 실험 기록을 재현하는 명령도 보존했다. 이 명령은 현재 R3를 학습하는 명령과 다르다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage verify
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage all
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase final --stage test --allow-test
.venv\Scripts\python.exe -m scripts.reproduce_experiments --phase pilot --stage all
```

저장된 대표 모델 검색 결과 세 개만 평가하는 명령이다. 정답이 미표시·미확정인 구간이 있으므로 `--allow-partial-annotations`가 필요하며 평가 시간·coverage를 함께 확인한다.

```bat
.venv\Scripts\python.exe -m scripts.evaluate --predictions "results/search/*.json" --annotations data/annotations/segments.csv --manifest data/manifest.csv --split test --allow-test --allow-partial-annotations --output reports/recomputed_test
```

과거 JSON의 절대 경로는 실행 위치의 기록이며 현재 실행 경로로 사용하지 않는다. 상대 경로 대응과 절차는 [재현 안내](docs/REPRODUCIBILITY.md) 및 `PORTABLE_PATH_MAP.json`에 있다.

## 코드 검증과 제출

```bat
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

실제 검증 환경은 Linux CPU이다. 테스트의 인공 배열·빈 영상은 소프트웨어 검증용이며 실제 학습 자료나 과제 성능으로 사용하지 않는다. 실행·재현 검증 기록은 `reports/verification.md`와 `reports/software_verification/`에 있으며 각 기록의 모델·시점을 함께 확인한다. R1·R2·R3 전체 9회 재학습의 검증 지표도 원래 기록과 일치하는지 확인했다. 제공 코드·모델·키포인트·라벨·실험 기록을 GitHub에 올리고 **원본 MP4와 데모 영상은 올리지 않는다.** `.gitignore`에도 영상 형식을 제외했다. 보고서는 수업 템플릿을 사용한 별도 PPTX/PDF이며, 데모 MP4는 실행 화면을 직접 녹화한다.
