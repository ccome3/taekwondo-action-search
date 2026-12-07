# 참고 자료

## 코드와 도구

- 수업 제공 `AI_ML_UnityProject.zip`: p1–p4 처리 흐름과 기준선 MLP 구조.
- Assignment 3의 3D 동작 후처리 코드: 원본 프레임·시각·검출 실패·화면 전환을 보존하는 추출 및 짧은 결측 보간 방식을 확장하였다.
- [MediaPipe Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker): 3D 관절 추출.
- [PyTorch](https://pytorch.org/): 모델 학습과 추론.
- [NumPy](https://numpy.org/), [SciPy](https://scipy.org/): 배열 및 신호 처리.
- [scikit-learn](https://scikit-learn.org/), [Matplotlib](https://matplotlib.org/): 성능 평가 및 시각화.
- [FastAPI](https://fastapi.tiangolo.com/): 로컬 검색 서버. 화면은 HTML5 video와 JavaScript로 구현하였다.

## 영상

[최종 사용 영상 29개](SOURCES_FINAL.csv)에는 제목·채널·URL·분할·관절 파일 정보가 있다. [제외 영상 8개](SOURCES_EXCLUDED.csv)에는 사용하지 않은 이유를 기록하였다. 사용 구간은 `data/annotations/segments.csv`, 원본별 분할은 `data/manifest.csv`를 따른다.

원본 영상과 데모 영상은 저장소에서 재배포하지 않는다. 공개 영상 사용 사유와 테스트 독립성은 [데이터셋](DATASET.md)에 설명하였다.
