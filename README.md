# 태권도 동작 검색

긴 태권도 영상에서 **막기·차기·지르기**를 검색하고 해당 시간으로 이동하는 프로그램이다. 게임 애니메이션을 위한 동작 참고 자료를 찾는 데 활용하는 것을 목표로 하였다. MediaPipe 3D 관절 좌표를 PyTorch MLP에 입력하며, 대기·이동은 **기타**, 관절 검출이나 예측 신뢰도가 부족한 구간은 **판정 보류**로 표시한다.

## 설치와 평가

Python **3.12**를 사용한다. 학습 환경은 Linux CPU / Python 3.12.16 / PyTorch 2.15.0+cpu이다. Windows 11 Pro에서 설치와 평가 실행을 확인하였다.

### Windows

1. **Code → Download ZIP**을 선택한 뒤 압축을 해제한다.
2. Python 3.12가 없다면 [공식 Windows 다운로드 페이지](https://www.python.org/downloads/windows/)에서 Python install manager를 설치하고 터미널에서 아래 명령을 실행한다.

   ```bat
   pymanager install 3.12
   py -3.12 --version
   ```

3. 프로젝트 폴더의 **`Setup_Windows.cmd`**를 실행한다. CPU용 가상환경과 패키지를 설치하며 인터넷 연결이 필요하다.
4. **`Evaluate_Model.cmd`**를 실행한다. 포함된 테스트 키포인트로 최종 모델을 평가하고 결과 화면을 연다. **MP4 없이 실행할 수 있다.**

평가 결과는 `runs/evaluation_실행시각/summary.html`에 저장된다. 브라우저가 자동으로 열리지 않으면 이 파일을 연다. 혼동행렬과 클래스별 지표도 같은 결과 폴더에 저장된다.

### 수동 설치

Windows 명령 프롬프트에서 프로젝트 폴더를 연 뒤 실행한다.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Linux에서는 `python3.12 -m venv .venv`와 `source .venv/bin/activate`로 가상환경을 만든 뒤 같은 pip 명령을 실행한다. 평가는 `python -m scripts.evaluate_model --no-open`으로 실행한다.

## 학습

설치 후 프로젝트 폴더의 탐색기 주소창에 `cmd`를 입력하여 명령 프롬프트를 연다. 최종 R3 조건을 seed **42·2026·3407**로 재학습하는 명령이다.

```bat
.venv\Scripts\python.exe -m scripts.reproduce_revision --experiments R3 --stage all
```

키포인트와 라벨에서 학습 데이터를 생성한 뒤 학습·검증을 수행한다. 결과는 `runs/revision_reproduction/R3/`에 저장되며 제출 모델을 덮어쓰지 않는다. 다시 실행할 때는 `--output runs/revision_repeat`처럼 새 출력 폴더를 지정한다.

강의 코드의 재실행 순서는 **`p1_2 → p2 → p3 → p4`**이다. 원본 영상에서 관절을 새로 추출할 때만 앞에 `p1`을 실행한다. 위 재학습 명령은 동일한 전처리를 적용하여 p2·p3·검증을 이어서 수행한다. 단계별 명령과 기준선·개선 실험 전체 재현 방법은 [실행 및 재현](docs/REPRODUCIBILITY.md)에 있다.

## 데모 실행

| 목적 | 실행 방법 |
|---|---|
| 새 영상 분석 | MP4 하나를 **`Analyze_Video.cmd`** 위로 끌어 놓는다. |
| 저장된 검색 결과 열기 | **`Open_Search.cmd`**를 실행한다. |
| 모델 성능 평가 | **`Evaluate_Model.cmd`**를 실행한다. |

분석이 끝나면 브라우저에서 동작을 선택하고 검색 결과를 클릭하여 해당 시간으로 이동한다. 영상 위 예측 라벨·확신도·관절과 시간별 예측을 함께 볼 수 있다. 기본 주소는 `http://127.0.0.1:8000`이다. 실행 창을 닫거나 `Ctrl+C`를 누르면 종료된다.

원본·데모 영상은 저장소에 포함하지 않는다. 이미 저장된 테스트 검색 결과를 재생하려면 [영상 출처와 파일명](docs/REPRODUCIBILITY.md#기존-테스트-영상-재생)에 따라 MP4를 별도로 준비한다. **한 사람의 전신이 보이는 영상**을 사용하며, 두 사람을 따로 추적하는 기능은 구현하지 않았다.

## 결과 요약

공개 영상 **29개를 학습 19개·검증 7개·테스트 3개**로 분리하였다. 학습에 포함된 원본 수는 막기 8개·차기 10개·지르기 10개·기타 14개이다. 한 영상에 여러 클래스가 있으므로 합산하지 않는다. 라벨 기준·독립성·공개 테스트 사용 사유는 [데이터셋](docs/DATASET.md), 영상별 출처는 [출처표](docs/SOURCES_FINAL.csv)에 정리하였다.

최종 모델은 **R3 MLP**이며 입력 크기는 `B × 15 × 99`, 구조는 `Flatten → 1485 → 128 → 64 → 4`이다. Adam, 학습률 0.001, batch 16, 30 epoch, 클래스 가중 교차 엔트로피를 사용한다. 학습에만 좌우 반전과 ±15° 회전을 적용한다.

아래는 같은 테스트 정답 시간 **258.01초**에서 계산한 세 seed 평균 ± 표준편차이다. 판정 보류는 분류 오답에 포함하고, 검색 구간은 같은 클래스의 IoU ≥ 0.5로 대응한다.

| 모델 | 시간 정확도 | 시간 Macro-F1 | 구간 검색 F1 |
|---|---:|---:|---:|
| F0 제공 MLP 기준선 | 16.05 ± 0.95% | 0.1725 ± 0.0175 | 0.0501 ± 0.0316 |
| F2 데이터 정제 전 | 43.25 ± 2.63% | 0.4314 ± 0.0332 | 0.2888 ± 0.0151 |
| R3 최종 모델 | **44.28 ± 3.27%** | **0.4525 ± 0.0422** | **0.3496 ± 0.0428** |

`Evaluate_Model.cmd`는 검증 성능으로 선택한 **seed 2026 모델 하나**를 평가한다. 예상 결과는 시간 정확도 **42.73%**, 시간 Macro-F1 **0.4386**, 검색 **TP 22 / FP 21 / FN 79**이며 위의 세 seed 평균과 다르다.

차기 검색 F1 평균은 F2의 0.2523에서 R3의 0.3673으로 높아졌다. 막기와 기타의 혼동, 빠른 연결 동작의 누락은 남아 있다. 개선 과정에서 기존 테스트의 실패를 분석했으므로 R3 수치는 **기존 테스트 재평가**이며, 새로운 미사용 테스트 성능은 아니다. R3 조건과 seed는 검증 자료로 선택하였다. 자세한 과정은 [실험과 분석](docs/EXPERIMENTS.md)에 있다.

결과 그림: [최종 혼동행렬](results/figures/confusion_matrix.png) · [학습 곡선](results/figures/learning_curves.png)

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `scripts/`, `taekwondo/`, `web/` | 관절 추출·후처리·학습·평가·검색 화면 |
| `data/` | 키포인트, 라벨, 원본별 분할표 |
| `models/final_model.pt`, `configs/` | 학습된 최종 모델과 실행 설정 |
| `experiments/` | 기준선·개선 실험의 입력 설정과 결과 |
| `results/` | 최종 결과 그림과 테스트 검색 예측 |
| `docs/` | 데이터·출처·실험·재현 설명 |

수업 제공 p1–p4 코드와 MLP를 바탕으로 구현하였다. 사용한 코드·도구의 출처는 [참고 자료](docs/SOURCES.md)에 정리하였다.
