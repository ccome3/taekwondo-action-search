# 현재 배포본 검증 기록

현재 모델은 **R3, seed 2026**이다. 체크포인트 SHA256은 `45313318939c364080408e2de2d491246b2d18636c7e8c15d230dd1c32bfeef9`이며, 검증 결과로 모델과 대표 시드를 고른 뒤 검색 설정을 confidence 0.5, 최소 구간 0.75초, 연결 간격 0초로 고정했다.

기존 테스트 영상은 이미 실패 분석에 사용되었으므로 R3의 결과를 **기존 테스트 재평가**라고 표기한다. 새로운 독립 홀드아웃 평가가 아니다. 테스트 결과에 맞춰 모델·시드·검색 설정을 다시 선택하지 않았다. 이전 F2 검증 기록은 [verification_historical_F2.md](verification_historical_F2.md)에 별도로 보존했다.

## 처음 실행하는 사람의 확인 순서

1. GitHub에서 프로젝트를 내려받아 압축을 푼다. Python 3.12가 설치된 Windows에서 `Setup_Windows.cmd`를 한 번 실행한다.
2. `Evaluate_Model.cmd`를 실행한다. 포함된 모델과 테스트 관절 데이터로 다시 추론하고, 정확도·F1·혼동행렬·검색 지표를 담은 결과 페이지를 연다. 이 과정에는 원본 MP4가 필요하지 않다.
3. 학습 과정을 다시 실행하려면 프로젝트 폴더에서 `.venv\Scripts\python.exe -m scripts.reproduce_revision --stage all`을 실행한다. R1·R2·R3 각각 세 시드, 총 아홉 번을 새 결과 폴더에서 실행한다. 제출 모델과 기존 실험 기록은 바꾸지 않는다.
4. 실제 영상 장면까지 확인하려면 별도로 준비한 MP4를 연결하고 `Open_Search.cmd`를 실행한다. 새 영상 분석은 `Analyze_Video.cmd`를 사용한다. GitHub 저장소에는 원본·데모 MP4가 포함되지 않는다.

구체적인 설치·파일 위치·예상 화면은 저장소 첫 화면의 `README.md`와 `docs/WINDOWS_QUICKSTART.md`를 따른다.

## MP4 없이 실제 결과를 다시 계산한 검증

현재 R3 모델과 포함된 테스트 NPZ 세 개로 `Evaluate_Model.cmd`가 호출하는 Python 기능을 실제 실행했다. 저장된 결과를 화면에 표시하기만 하는 검사가 아니라 **관절 데이터에서 모델 추론과 지표 계산을 다시 수행한 검사**이다.

- 총 641개 창의 예측, 타임라인, 검색 구간이 원래 R3 재평가 결과와 정확히 일치했다.
- 같은 확정 정답 258.007133초에서 시간 기준 분류 지표와 구간 검색 지표가 일치했다.
- 결과 HTML의 데스크톱·모바일 폭에서 가로 넘침과 JavaScript 오류가 없었다.
- 원본 MP4 없이 실행을 완료했다.

기록: `software_verification/evaluate_launcher_r3/verification.json`.

## 세 시드 실험의 공개 명령 재현 검증

공개 명령 `python -m scripts.reproduce_revision --stage all`의 실행 경로로 R1·R2·R3을 별도 폴더에서 다시 만들고 학습·검증했다.

| 확인 항목 | 실제 결과 |
|---|---|
| 재학습 횟수 | 세 조건 × 세 시드 = 아홉 번, 각 30 epoch |
| 데이터 배열 | 세 조건 모두 원래 배열과 정확히 일치 |
| 선택 epoch와 대표 시드 | 아홉 번의 선택 epoch와 조건별 대표 시드가 일치 |
| 검증 지표 | 시간 Macro-F1·정확도·판정률·검색 F1의 조건별 평균이 정확히 일치 |
| 가중치 | 아홉 모델 중 여덟 개는 모든 텐서가 정확히 일치. R1 seed42는 최대 절댓값 차이 0.000002531이며 검증 지표는 동일 |
| 기존 기록 보호 | 새 출력 폴더만 사용하며 제출 모델과 원래 실험을 덮어쓰지 않음 |
| 테스트 분리 | 재학습·검증 명령에서 테스트 관절 파일을 열지 않음 |

기록: `software_verification/revision_reproduction.json`.

별도 폴더에 실제 저장소와 같은 `experiments/revision/R1`, `R2`, `R3` 배치를 만들고 원래 작업 공간의 파일 읽기를 차단한 상태에서 공개 명령의 `verify`와 `build`를 실행했다. 원래 작업 공간에 접근한 시도는 0회였고, 세 데이터셋의 모든 배열이 원래 배열과 정확히 일치했다. 검증에 필요한 학습·검증 관절 파일만 복사했으며 테스트 관절 파일과 MP4는 복사하지 않았다. 기록은 `software_verification/revision_portability.json`에 있다.

## 소프트웨어 검사

`python -m unittest discover -s tests -v`로 **77개 검사가 32.675초에 통과**했다. 로그는 `software_verification/revision_unit_tests.txt`에 있다.

검사에는 다음 내용이 포함된다.

- 결측·보간·화면 전환·프레임 속도 변환 뒤 원본 초 단위 시각 보존
- 미표시 구간의 기타 라벨 자동 생성 금지, 잘못되거나 겹친 정답 구간 거부
- 학습·검증·테스트 원본 분리와 기본 데이터 생성 시 테스트 입력 접근 금지
- 관절 정규화와 품질 기준, 긴 결측의 판정 보류 처리
- `p1_2 → p2 → p3 → p4` 명령 연결, 체크포인트 저장·읽기·검색 JSON 생성
- 파일 해시 확인, 한글·공백 경로, 프로젝트 외부 영상 복사, 모델 포인터 확인
- 좌우 반전의 관절 대응과 두 번 반전 시 복원, 회전 시 뼈 길이 보존, 시간 축 변형 금지
- 증강을 끄면 기존 학습 동작을 유지하며 검증·테스트에는 증강하지 않음

검사 코드가 만든 인공 배열·빈 영상·임시 가중치는 소프트웨어 확인용이다. 실제 태권도 학습 자료나 과제 성능 결과로 계산하지 않는다.

## 영상 재생 파일과 이전 기록

이전 F2 단계에서 분할 MP4의 브라우저 재생 시각과 실제 표시 프레임이 어긋나는 문제를 확인했다. 재인코딩 없이 별도 faststart 재생본을 만들었고, 세 영상의 압축 스트림·프레임 수·FPS·길이를 유지했다. 전체 18,034프레임의 PTS 차이는 0초였다. 원본 영상과 관절 NPZ는 바꾸지 않았다. 기록은 `software_verification/final_browser/playback_remux_receipt.json`에 있다.

`final_browser/`의 F2 화면과 `history/F2/release_validation.json`의 이전 패키지 검사는 당시 버전의 기록이다. 현재 모델의 분류 성능이나 현재 UI의 검증 결과로 대신 사용하지 않는다.

## 실행 환경과 확인 범위

실제 학습·소프트웨어 검사·공개 명령 재현은 **Linux CPU**에서 수행했다. 자동 Windows 검사는 수행하지 않았다. 별도로 2026-12-08 사용자가 Windows 11 Pro에서 Setup_Windows.cmd → Evaluate_Model.cmd 설치·평가 흐름이 정상 실행됨을 확인했다. NVIDIA GPU 가속과 Windows의 새 MP4 분석은 확인하지 않았다.

`requirements.txt`의 직접 의존성 10개는 실제 설치 버전과 일치한다. 공식 PyPI 및 PyTorch CPU 저장소에서 Windows Python 3.12용 호환 배포 파일을 확인했고, Windows 환경 조건을 적용한 설치 전 의존성 계산에서 52개 패키지의 조합이 해결되었다. 패키지를 설치한 검사는 아니며 Windows 실행 성공을 뜻하지 않는다. 기록은 `software_verification/windows_dependency_audit.json`에 있다.

소프트웨어 검사 통과는 모든 태권도 동작을 정확히 분류한다는 뜻이 아니다. 데이터와 실제 성능은 `docs/DATASET.md`, `experiments/revision/`의 검증 결과 및 기존 테스트 재평가 기록을 함께 확인한다.
