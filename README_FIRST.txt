태권도 동작 검색 — 먼저 읽어 주세요

GitHub: https://github.com/ccome3/taekwondo-action-search
현재 최종 모델: R3, seed 2026

처음 보는 사람도 결과를 확인하는 순서

1. GitHub 프로젝트 페이지에서 Code → Download ZIP을 누르고, 다운로드한 ZIP을 모두 푼다.
2. Python 3.12가 설치된 Windows에서 Setup_Windows.cmd를 한 번 실행한다.
   Python이 없으면 docs/WINDOWS_QUICKSTART.md의 'Python 3.12 준비'를 먼저 따른다.
3. Evaluate_Model.cmd를 더블 클릭한다. MP4 없이 포함된 관절 자료와 최종 모델로
   테스트 영상 3개의 예측과 정답 비교를 새로 계산한다.
4. 계산이 끝나면 브라우저에 한국어 결과 화면이 열린다. 정확도, Macro-F1,
   동작별 성능, 검색에 성공하거나 놓친 구간 수를 확인한다.
   다시 보려면 runs/evaluation_실행시각/summary.html을 더블 클릭한다.
   브라우저가 자동으로 열리지 않아도 같은 파일로 확인할 수 있다.

실행할 때마다 새 결과 폴더를 만들며, 학습된 모델과 이전 실험은 변경하지 않는다.
이 평가는 대표 모델 1개의 결과이다. 보고서의 여러 seed 평균과는 구분한다.
현재 대표 모델의 시간 정확도는 약 42.73%, 시간 Macro-F1은 0.4386이다.
이전에 실패 분석에 사용한 테스트 영상을 다시 평가하는 것이며,
새로운 독립 테스트 성능으로 해석하지 않는다.

원본 영상에서 검색 결과를 재생하는 순서

1. 프로젝트 ZIP을 새 폴더에 모두 압축 해제한다.
2. 영상 재생을 보려면 별도 Taekwondo_Demo_Videos.zip도 해제하고,
   그 안의 data 폴더를 프로젝트의 data 폴더와 합친다.
   data/videos/playback 안에 태극 1·2·3장 MP4 세 개가 들어가면 된다.
3. Python 3.12가 설치된 Windows에서 Setup_Windows.cmd를 한 번 실행한다.
4. Open_Search.cmd를 실행한다. 저장된 세 영상의 검색 결과가 열린다.
   막기·차기·지르기를 선택하고 결과를 누르면 해당 시각으로 이동한다.
5. 새로운 영상은 MP4 파일을 Analyze_Video.cmd 위로 끌어 놓는다.
   관절 추출과 검색을 마친 뒤 브라우저가 열린다.

원본 영상은 이 코드 ZIP에 포함하지 않는다. 영상 없이도 포함된 키포인트로
분류와 평가를 재실행할 수 있다. 명령은 README.md와 docs/REPRODUCIBILITY.md에 있다.

Windows 실행 파일을 제공하지만 실제 검증 환경은 Linux CPU이다.
Windows 11에서 Setup_Windows.cmd → Evaluate_Model.cmd 실행은 사용자가 확인했다.
NVIDIA GPU 가속과 새 MP4 분석의 Windows 실행은 별도 확인 대상이다.
최종 모델은 한 명의 주시연자가 보이는 영상 기준이며 두 사람 추적은 구현 범위에 포함하지 않는다.

GitHub에는 코드·모델·키포인트·라벨·실험 기록을 올리고,
원본 MP4와 별도 데모 영상 묶음은 올리지 않는다.
