"""Rebuild the pilot experiment record from real train/validation outputs."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "comparison"
OUT.mkdir(exist_ok=True)
registry = json.loads((ROOT / "experiment_registry.json").read_text())
rows, details = [], []
for experiment in registry:
    run = ROOT / experiment["run_name"] / "seed_42"
    training_run = ROOT / experiment.get("training_run_name", experiment["run_name"]) / "seed_42"
    metrics = json.loads((training_run / "metrics.json").read_text())
    config = json.loads((training_run / "config.json").read_text())
    evaluation = json.loads((run / "evaluation_val/metrics/summary.json").read_text())
    integrity = json.loads((run / "evaluation_val/comparison_integrity.json").read_text())
    operating = evaluation["operating_with_abstentions"]
    pose = evaluation["model_with_pose_abstentions"]
    row = {**experiment, "training_run_name": experiment.get("training_run_name", experiment["run_name"]),
           "experiment_type": experiment.get("experiment_type", "classifier_or_input"),
           "seed": 42, "best_epoch": metrics["best_epoch"],
           "train_windows": metrics["train"]["n_samples"],
           "valid_validation_windows": metrics["val"]["n_samples"],
           "fixed_scored_windows": operating["n_samples"],
           "validation_original_videos": evaluation["n_original_videos"],
           "parameters": metrics["parameter_count"],
           "train_macro_f1": metrics["train"]["macro_f1"],
           "valid_only_accuracy": metrics["val"]["accuracy"],
           "valid_only_macro_f1": metrics["val"]["macro_f1"],
           "operating_accuracy": operating["accuracy"],
           "operating_macro_f1": operating["macro_f1"],
           "pose_coverage": pose["coverage"],
           "operating_coverage": operating["coverage"],
           "operating_block_recall": operating["classification_report"]["block"]["recall"],
           "operating_kick_recall": operating["classification_report"]["kick"]["recall"],
           "operating_punch_recall": operating["classification_report"]["punch"]["recall"],
           "operating_background_recall": operating["classification_report"]["background"]["recall"],
           "event_f1": evaluation["events"]["overall"]["f1"],
           "event_macro_f1": evaluation["events"]["macro_f1"],
           "split_hash": metrics["split_hash"],
           "metrics_path": str(training_run / "metrics.json"),
           "evaluation_path": str(run / "evaluation_val/metrics/summary.json"),
           "result": f"고정159창 운영 Macro-F1 {operating['macro_f1']:.4f}, 판정 coverage {operating['coverage']:.4f}, 검색 event F1 {evaluation['events']['overall']['f1']:.4f}",
           "pilot_only": True, "test_evaluated": False}
    rows.append(row)
    details.append({"experiment": experiment, "training": metrics, "config": config,
                    "evaluation": evaluation, "integrity": integrity})
assert all(row["fixed_scored_windows"] == 159 for row in rows)
assert len({row["split_hash"] for row in rows}) == 1
with (OUT / "diagnosis_change_result_next.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(OUT / "all_results.json").write_text(json.dumps({
    "created_at": datetime.now(timezone.utc).isoformat(), "pilot_only": True,
    "protocol": {"seeds": [42], "train_original_videos": 10, "val_original_videos": 5,
                 "known_validation_performers": 1, "fixed_scored_windows": 159,
                 "partial_annotation_duration_sec": 104.2,
                 "test_evaluated": False,
                 "caveats": ["Not final results; source count remains incomplete.",
                              "Only one seed and one known validation performer.",
                              "Window overlap makes samples correlated.",
                              "Valid-only sample membership changes in E3 and E6.",
                              "Event boundaries have manual sampling uncertainty.",
                              "Hyperparameters were compared on validation; no test data were used."]},
    "rows": rows, "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")

names = [row["experiment"] for row in rows]
x = np.arange(len(rows))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
for offset, key, label, color in [(-.18, "operating_macro_f1", "Operating Macro-F1", "#386CB0"),
                                  (.18, "event_f1", "Event F1 (IoU >= .5)", "#D18745")]:
    values = [row[key] for row in rows]
    bars = axes[0].bar(x + offset, values, width=.34, color=color, label=label)
    axes[0].bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
for key, label, marker in [("pose_coverage", "Pose-valid / 159", "o"),
                            ("operating_coverage", "Accepted predictions / 159", "s")]:
    axes[1].plot(x, [row[key] for row in rows], marker=marker, label=label)
for ax in axes:
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
axes[0].set_title("Fixed 159 scored windows / 5 validation videos")
axes[1].set_title("Pose quality and confidence abstentions")
fig.suptitle("Pilot only · seed 42 · partial annotations · no test evaluation", fontsize=12)
fig.savefig(OUT / "operating_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

recall = np.asarray([[row[f"operating_{label}_recall"] for row in rows]
                     for label in ["block", "kick", "punch", "background"]])
fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
im = ax.imshow(recall, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(x, names)
ax.set_yticks(range(4), ["Block (n=66)", "Kick (n=15)", "Punch (n=48)", "Background (n=30)"])
for (r, c), value in np.ndenumerate(recall):
    ax.text(c, r, f"{value:.1%}", ha="center", va="center", color="white" if value > .55 else "#172238")
ax.set_title("Pilot operating recall: all 159 fixed truth windows, abstentions count as misses")
fig.colorbar(im, ax=ax, label="Recall")
fig.savefig(OUT / "per_class_recall.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = ["# 예비 개선 실험 기록", "",
         "이 기록은 최종 제출 성능이 아니다. 현재 확보한 학습 원본 10개와 검증 원본 5개로 seed 42만 실행했다. 검증 5개는 같은 알려진 시연자이며, 원본 수와 사람 수를 구분해야 한다. 추가 영상이 도착하면 분할을 다시 고정하고 기준선과 최종 후보를 3개 seed로 반복한다.", "",
         "평가 대상은 모든 실험에서 같은 원본 시간 좌표의 159개 창이다. 관절 검출 실패와 신뢰도 미달을 판정보류로 기록하고, 운영 지표에서는 이를 오답에 포함했다. 겹치는 창은 독립 표본이 아니다. 전체 후보 313개 중 모호하거나 정답이 없는 154개는 동일하게 제외했다. 평가한 정답 구간은 104.2초이며 검색 구간 점수에는 수동 경계 근사와 부분 라벨 평가의 한계가 있다.", "",
         "E3와 E6은 관절 품질 기준이 달라 유효창만의 정확도·F1을 이전 행과 직접 비교하면 안 된다. 비교의 중심은 같은 159개 정답 창에서 계산한 운영 Macro-F1, 판정 범위와 클래스별 재현율이다.", "",
         "| 실험 | 변경 기준 | 변경한 요소 | 유효창 수 | 운영 Macro-F1 | 판정 coverage | Event F1 |", "|---|---|---|---:|---:|---:|---:|"]
for row in rows:
    lines.append(f"| {row['experiment']} | {row['parent'] or '기준선'} | {row['one_change']} | {row['valid_validation_windows']} | {row['operating_macro_f1']:.4f} | {row['operating_coverage']:.1%} | {row['event_f1']:.4f} |")
lines += ["", "각 비교는 부모 실험에서 한 요소를 바꾼 결과이다. E5와 E6의 비교 기준은 E3이며, E4의 스무딩을 누적하지 않았다. E7은 E6 모델과 분류 결과를 그대로 사용한 검색 후처리 변경이며 새로운 분류기 학습이 아니다. 가중 CE를 사용한 실험의 loss는 일반 CE와 정의가 달라 loss 크기만으로 모델을 비교하지 않았다.", ""]
for row in rows:
    lines += [f"## {row['experiment']}", "", row["diagnosis"], "",
              f"변경: {row['one_change']}.", "", row["result"] + ".", "", row["next_step"], ""]
lines += ["## 해석할 때 지킬 사항", "",
          "SG로 좌표의 2차 차분이 작아져도 빠른 실제 동작 정보가 함께 줄 수 있다. E4는 전체 운영 점수와 검색 지표가 높아졌지만 막기 재현율은 E3보다 낮았다. 하나의 점수만으로 모든 클래스가 개선됐다고 쓰지 않는다.", "",
          "누락 좌표는 0으로 대치한다. 별도 missing-mask 채널이 없으므로 실제 0인 좌표와 명시적으로 구분하지 못한다. 몸통 정규화나 관절 허용 기준은 이를 완전히 해결하지 못한다.", "",
          "Temporal CNN의 파라미터 수가 적다는 사실만으로 성능 개선을 보장하지 않는다. 검증 결과가 좋지 않은 시도도 그대로 남긴다. 이번 결과는 검증 자료를 사용한 탐색 과정이며, 최종 모델과 설정을 고정하기 전까지 테스트 성능을 확인하지 않는다.", ""]
(OUT / "pilot_analysis.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"experiments": len(rows), "output": str(OUT), "test_evaluated": False}, ensure_ascii=False))
