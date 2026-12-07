# 차기 학습 자료 재검토 — 담당 B

Read-only re-audit of 33 confirmed kick intervals from 5 training videos. Original labels/model/test results unchanged. Audit is after seeing prior final test results, not a new blind evaluation.

## 결과

- 5개 원본의 confirmed kick 33구간을 전수 검토했다.
- 28구간에는 실제 발차기 신전이 보인다.
- **AL09XBAL4i8의 5구간은 차기가 아니라 무릎 올리기·유지 연습이다.** 모든 원본 프레임으로 확인했다.
- 원본 라벨·모델·시험 결과는 수정하지 않았다.

## 우선 수정 후보

| 영상 | 기존 구간(초) | 확인 결과 | 권장 |
|---|---|---|---|
| AL09XBAL4i8 | 167.4–169.0 | 발 신전 없는 무릎 올리기/유지 | confirmed kick에서 제외 |
| AL09XBAL4i8 | 171.5–172.8 | 발 신전 없는 무릎 올리기/유지 | confirmed kick에서 제외 |
| AL09XBAL4i8 | 176.0–177.5 | 발 신전 없는 무릎 올리기/유지 | confirmed kick에서 제외 |
| AL09XBAL4i8 | 181.0–182.8 | 발 신전 없는 무릎 올리기/유지 | confirmed kick에서 제외 |
| AL09XBAL4i8 | 183.6–185.1 | 발 신전 없는 무릎 올리기/유지 | confirmed kick에서 제외 |

기타 영상은 실제 차기가 맞지만, 준비 동작이나 회수 후 무릎 유지가 포함되어 있다. 특히 0.5초 창은 전체 차기 구간 안에서도 신전 없이 준비/유지만 담을 수 있다. 같은 클래스 구간 정의를 먼저 정한 다음 학습 데이터 창을 점검해야 한다.

## 구간별 기록

### AL09XBAL4i8 #1 — 164.2–165.7초
- 판정: genuine_kick
- 실제 관찰: 정면에서 무릎을 올린 뒤 발이 머리 높이 이상으로 완전히 뻗고 다시 접힌다. 164.8–165.2에는 접은 무릎 유지, 끝부분에는 착지/가드가 포함된다. 발끝이 상단에 매우 가깝다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_01_164.20_165.70.jpg

### AL09XBAL4i8 #2 — 167.4–169.0초
- 판정: not_a_kick_knee_raise_only
- 실제 관찰: 모든 원본 프레임에서 무릎만 들어 올려 약167.8–168.4 유지 후 내린다. 발을 전방으로 뻗는 신전이 없다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_dense_02_167.40_169.00.jpg

### AL09XBAL4i8 #3 — 169.9–170.8초
- 판정: genuine_kick_with_visual_contamination
- 실제 관찰: 170.3–170.4에 실제 발 신전. 최고점 발끝이 화면 상단 밖으로 잘리고, 170.6부터 인물 복제 형태의 편집 전환이 라벨 끝까지 섞인다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_03_169.90_170.80.jpg

### AL09XBAL4i8 #4 — 171.5–172.8초
- 판정: not_a_kick_knee_raise_only
- 실제 관찰: 모든 원본 프레임에서 무릎 올리기/유지/내리기만 보인다. 약171.8–172.2 동안 발은 아래로 접힌 상태이다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_dense_04_171.50_172.80.jpg

### AL09XBAL4i8 #5 — 173.7–175.1초
- 판정: genuine_kick
- 실제 관찰: 173.9 무릎을 올리고174.09 발 신전 후 접고 착지한다. 실제 앞차기가 분명하다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_05_173.70_175.10.jpg

### AL09XBAL4i8 #6 — 176.0–177.5초
- 판정: not_a_kick_knee_raise_only
- 실제 관찰: 모든 원본 프레임에서176.3–176.9 무릎을 굽혀 높게 유지하고 다시 내린다. 무릎 신전이 없다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_dense_06_176.00_177.50.jpg

### AL09XBAL4i8 #7 — 178.2–179.6초
- 판정: genuine_kick
- 실제 관찰: 178.4 무릎을 올리고178.59 수직에 가까운 높은 앞차기를 수행한 뒤 접고 착지한다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_07_178.20_179.60.jpg

### AL09XBAL4i8 #8 — 181.0–182.8초
- 판정: not_a_kick_knee_raise_only
- 실제 관찰: 측면 모든 원본 프레임에서181.3–182.0 무릎은 약90도 굽힌 채 유지된다. 발이 앞으로 뻗지 않고 그대로 내려온다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_dense_08_181.00_182.80.jpg

### AL09XBAL4i8 #9 — 183.6–185.1초
- 판정: not_a_kick_knee_raise_only
- 실제 관찰: 측면 모든 원본 프레임에서183.9–184.6 무릎만 올려 유지한다. 발 신전 없이 착지한다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_dense_09_183.60_185.10.jpg

### AL09XBAL4i8 #10 — 186.0–187.5초
- 판정: genuine_kick
- 실제 관찰: 측면에서186.32 발이 전방으로 뻗는다.186.5–186.9 접은 무릎 유지 후 착지한다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_10_186.00_187.50.jpg

### AL09XBAL4i8 #11 — 188.4–189.9초
- 판정: genuine_kick
- 실제 관찰: 측면에서188.89 높은 앞차기 신전과 회수가 확인된다. 손을 가드로 가져가는 준비가 앞부분에 포함된다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_11_188.40_189.90.jpg

### AL09XBAL4i8 #12 — 190.8–192.2초
- 판정: genuine_kick
- 실제 관찰: 정면191.09–191.19 발이 머리 위까지 뻗고 접혀 내려온다.191.4–191.6 무릎 유지 포함.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_12_190.80_192.20.jpg

### AL09XBAL4i8 #13 — 193.8–194.8초
- 판정: genuine_kick_with_visual_contamination
- 실제 관찰: 194.5에 실제 높은 앞차기 신전.194.5 이후 끝 자세가 정지한 듯 유지되고194.8 전후에 장면 전환이 시작된다. 회수는 다음 장면으로 생략된다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/AL09XBAL4i8_13_193.80_194.80.jpg

### Ga4lPtUsjx4 #1 — 369.1–370.8초
- 판정: genuine_kick_with_boundary_padding
- 실제 관찰: 샌드백을 향해 실제 앞차기를 뻗고 접는다.369.5–369.8 신전,370.1 무렵 착지.370.2–370.8은 착지 후 가드/이동이 중심이다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_01_369.10_370.80.jpg

### Ga4lPtUsjx4 #2 — 374.8–376.5초
- 판정: genuine_kick_with_boundary_padding
- 실제 관찰: 375.2–375.7 샌드백을 차는 실제 신전이 보인다.376.0 무렵 발을 내리고376.2 이후 가드/이동이 이어진다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_02_374.80_376.50.jpg

### Ga4lPtUsjx4 #3 — 380.7–382.1초
- 판정: genuine_kick_with_boundary_padding
- 실제 관찰: 작은 도약 뒤381.0–381.2 샌드백에 실제 발 신전이 있다.381.3–381.7에는 접은 무릎을 의도적으로 유지한다.380.8 부근 머리 꼭대기가 상단에 닿거나 일부 잘린다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_03_380.70_382.10.jpg

### Ga4lPtUsjx4 #4 — 383.7–385.1초
- 판정: genuine_kick_with_boundary_padding
- 실제 관찰: 도약과384.0–384.2 발 신전이 실제로 보인다.384.3–384.7 무릎 회수 자세를 유지한 뒤 착지한다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_04_383.70_385.10.jpg

### Ga4lPtUsjx4 #5 — 399.4–401.3초
- 판정: genuine_kick
- 실제 관찰: 뛰어 들어가는 준비와 도약 후400.3–400.4 샌드백 발차기 신전이 확인된다.일반 품새 앞차기보다 큰 도약/양팔 움직임을 동반한다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_05_399.40_401.30.jpg

### Ga4lPtUsjx4 #6 — 405.7–407.7초
- 판정: genuine_kick_with_boundary_padding
- 실제 관찰: 406.1–406.3 도약 후406.4–406.6 발을 뻗어 샌드백을 찬다.407.2 이후 다시 팔을 내밀고 자세를 벌리는 준비가 꼬리에 섞인다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_06_405.70_407.70.jpg

### Ga4lPtUsjx4 #7 — 412.6–414.7초
- 판정: genuine_kick_with_boundary_padding
- 실제 관찰: 413.0 부근 도약 후413.4–413.6 발차기 신전이 보인다.414.1 이후 발차기를 끝내고 팔/가드/이동 동작이 이어진다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/Ga4lPtUsjx4_07_412.60_414.70.jpg

### WvnQmtjBmo8 #1 — 73.0–74.1초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 초반73.0–73.2는 직전 얼굴막기 종료 자세.73.3부터 준비/무릎 올리기,73.7–74.0 실제 높은 발 신전.74.1 이후 다음 지르기 팔 준비와 다리 회수가 겹친다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/WvnQmtjBmo8_01_73.00_74.10.jpg

### WvnQmtjBmo8 #2 — 86.0–87.0초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 86.0–86.2 직전 얼굴막기 자세가 포함된다.86.3 이후 다리를 들어86.6–86.8 실제 발 신전.87.0 이후 다음 지르기 준비와 겹친다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/WvnQmtjBmo8_02_86.00_87.00.jpg

### u_-gfpYK5NQ #1 — 48.15–49.1초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 48.2–48.5 팔 준비/체중 이동 이후48.7–49.0 높은 앞차기 신전.49.1 이후 다음 지르기 팔 준비가 시작된다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/u_-gfpYK5NQ_01_48.15_49.10.jpg

### u_-gfpYK5NQ #2 — 61.15–62.1초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 61.2–61.5 팔 준비/체중 이동 이후61.7–62.0 실제 앞차기 신전.62.1 이후 회수와 다음 팔 준비가 겹친다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/u_-gfpYK5NQ_02_61.15_62.10.jpg

### u_-gfpYK5NQ #3 — 98.6–99.65초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 98.6–99.1 팔 준비/이동 이후99.2–99.5 정면 실제 앞차기 신전.99.7 이후 팔 준비가 겹친다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/u_-gfpYK5NQ_03_98.60_99.65.jpg

### u_-gfpYK5NQ #4 — 105.35–106.3초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 105.4–105.8 팔 준비 이후105.9–106.2 정면 발 신전.106.3 이후 회수와 다음 팔 준비가 겹친다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/u_-gfpYK5NQ_04_105.35_106.30.jpg

### u_-gfpYK5NQ #5 — 111.8–112.85초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 111.8–112.3 준비 동작 이후112.4–112.7 실제 발차기 신전.112.9 이후 다음 팔 준비가 겹친다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/u_-gfpYK5NQ_05_111.80_112.85.jpg

### FggbmUaZlkA #1 — 10.85–12.2초
- 판정: genuine_kick_with_overlap
- 실제 관찰: 11.3–11.6 앞차기 신전이 분명하다.11.8 이후에는 접은 무릎을 내리는 동안 다음 지르기의 팔 준비가 동시에 섞인다.실제 지르기 신전은12.3 부근으로 라벨 밖이다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/FggbmUaZlkA_01_10.85_12.20.jpg

### FggbmUaZlkA #2 — 23.15–24.65초
- 판정: genuine_kick_with_overlap
- 실제 관찰: 23.7–24.0 실제 앞차기 신전.24.2–24.6 회수/착지와 다음 팔 준비가 함께 보인다.실제 지르기는24.8 부근 라벨 밖이다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/FggbmUaZlkA_02_23.15_24.65.jpg

### FggbmUaZlkA #3 — 81.5–82.95초
- 판정: genuine_kick_with_overlap
- 실제 관찰: 82.0–82.4 실제 발 신전.82.6 이후 회수하면서 다음 팔 준비가 겹친다.다음 지르기 신전은83.1 부근이다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/FggbmUaZlkA_03_81.50_82.95.jpg

### FggbmUaZlkA #4 — 94.4–95.8초
- 판정: genuine_kick_with_overlap
- 실제 관찰: 94.9–95.2 실제 발 신전.95.4 이후 접은 무릎 회수와 다음 팔 준비가 동시에 보인다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/FggbmUaZlkA_04_94.40_95.80.jpg

### FggbmUaZlkA #5 — 113.55–114.4초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 113.6–113.9 준비 이후114.1–114.3 정면에서 실제 높은 발 신전.114.4 이후 다음 팔 준비가 시작되어 현재 끝경계는 적절하다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/FggbmUaZlkA_05_113.55_114.40.jpg

### FggbmUaZlkA #6 — 120.1–120.95초
- 판정: genuine_kick_with_preparation
- 실제 관찰: 120.2–120.5 준비 이후120.6–120.8 정면 앞차기 신전.121.0 이후 다음 팔 준비가 겹치므로 현재 끝경계는 적절하다.
- 증거: /workspace/scratch/ea196d57e186/analysis/kick_reaudit_20261207/tutorials_b_frames/FggbmUaZlkA_06_120.10_120.95.jpg
