# 출처와 재사용

- 수업 제공 `AI_ML_UnityProject.zip` 안의 Python p1–p4 흐름과 `p3_train_mlp.py` 기준 MLP 구조를 사용했다. MNIST와 사용하지 않는 Unity·리타기팅 파일은 이 프로젝트에 포함하지 않았다.
- 이전 과제의 최종 제출물 `Assignment3_Code_Submission.zip`에서 원본 프레임·시각·검출 실패·화면 전환을 보존하는 추출 방식을 발전시켰다. 짧은 결측 보간과 Savitzky–Golay 처리 원리를 공통 전처리에 반영했다. 당시 택견 결과 수치는 이번 태권도 분류 성능으로 사용하지 않는다.
- MediaPipe Pose: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
- PyTorch: https://pytorch.org/get-started/locally/
- NumPy/SciPy/scikit-learn/Matplotlib: 배열 처리·신호 처리·평가·시각화에 사용한다.
- FastAPI/HTML5 video: 로컬 영상 재생과 시간 구간 검색 화면에 사용한다.
- yt-dlp: https://github.com/yt-dlp/yt-dlp — 공개 영상 후보의 로컬 확보 보조 도구이다. 실제 영상 출처는 후보표와 최종 manifest에 각각 기록한다.

공개 영상 37개 URL을 수집한 뒤 실제 화면을 검토하여 원본 ID 기준 29개를 채택하였다. 초기 24개·추가 11개·차기 감사 후 추가 2개이며, 현재 학습 19개·검증 7개·테스트 3개이다. `docs/SOURCES_FINAL.csv`에는 최종 29개의 제목·업로더·채널·URL·분할·다운로드 메타데이터를, `docs/SOURCES_EXCLUDED.csv`에는 제외한 8개와 사유를 기록하였다. `data/candidates.csv`는 초기 후보표이므로 최종 데이터 목록을 대신하지 않는다. 실제 사용 구간은 `data/annotations/segments.csv`, 원본별 분할은 `data/manifest.csv`, 수집량과 라벨 집계는 `docs/DATASET.md`를 따른다. 원본 영상과 데모 MP4는 GitHub에 재배포하지 않는다.

직접 테스트 영상을 마련하기 어려운 사유: 태권도 수련 경험이 없고 주변에서 시범 동작을 수행할 사람을 확보하기 어려워 공개 연속 영상으로 테스트 자료를 대신하였다. TKS 관련 태극 1·2·3장 세 영상은 학습·검증과 원본 ID 및 확인된 제작군이 겹치지 않도록 분리하였다. 시연자·채널·제작군을 묶은 관리 그룹의 개수를 사람 수로 해석하지 않는다. 인터넷 전체의 재업로드와 시연자 중복을 모두 확인한 것은 아니므로 완전한 인물 독립성을 주장하지 않는다.

## 차기 감사 후 추가한 원본

- [태권도 기본 발차기 #martialarts #taekwondo #kick #frontkick #roundhousekick #sidekick #stretch #태권도 #옆차기 #발](https://www.youtube.com/watch?v=LY9pQ0VR2FM) — 채널: Do With Martial Arts; 채널 ID: `UCEW2BZyZWrPe0WcUqnJtkFQ`.
- [국가대표 급 앞차기!! #taekwondo #태권도 #tkd #exercise #kick #발차기 #국가대표](https://www.youtube.com/watch?v=p86oUxBos1o) — 채널: TEAM S TAEKWONDO; 채널 ID: `UC_2cseAsgXWrGXT0_hNwC_g`.

두 영상은 채널 메타데이터가 기존 자료와 겹치지 않아 별도 학습 출처 그룹으로 관리한다. 시연자 이름과 다른 채널 영상의 동일 인물 여부는 확인하지 못했다. 9개 차기 구간을 추가했지만 새 원본은 위 두 개이며, 나머지 네 구간은 기존 D01 영상에서 가져왔다.

기존 테스트 실패를 본 뒤 차기 라벨을 감사하고 개선했으므로, 현재 테스트 결과는 새 미열람 데이터가 아닌 기존 테스트 재평가이다. 구체적인 변경 근거와 검증 실험은 `docs/KICK_DATA_AUDIT.md`를 따른다. F0·F1·F2 출처와 실험은 과거 입력으로 수행한 기록이며, 현재 데이터·모델 구성을 대신하지 않는다.
