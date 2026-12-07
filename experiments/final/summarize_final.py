"""Create report tables and plots from completed, frozen validation/test results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "summary"
OUT.mkdir(exist_ok=True)
validation = json.loads((ROOT / "validation_comparison.json").read_text())
test = json.loads((ROOT / "test_comparison.json").read_text())
selection = json.loads((ROOT / "selection_freeze.json").read_text())
qc = json.loads((ROOT / "dataset_qc.json").read_text())

fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
x = np.arange(4)
metrics = [("duration_macro_f1", "Time-weighted\nMacro-F1"), ("duration_accuracy", "Time-weighted\naccuracy"),
           ("duration_coverage", "Prediction\ncoverage"), ("event_f1", "Search event F1\n(IoU >= .5)")]
for offset, group, color, label in zip([-.18, .18], test["groups"], ["#8795A8", "#286F98"], ["Baseline F0", "Selected F2"]):
    means = np.asarray([group[key + "_mean"] for key, _ in metrics])
    std = np.asarray([group[key + "_std"] for key, _ in metrics])
    bars = ax.bar(x + offset, means, width=.34, yerr=std, capsize=4, color=color, label=label)
    for bar, mean, error in zip(bars, means, std):
        ax.text(bar.get_x() + bar.get_width()/2, mean + error + .02, f"{mean:.3f}", ha="center", fontsize=10)
ax.set(xticks=x, xticklabels=[label for _, label in metrics], ylim=(0, 1.03), ylabel="Score / fraction",
       title="Frozen test: mean ± population SD across 3 seeds")
ax.grid(axis="y", alpha=.2)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left")
fig.supxlabel(f"Same 3 test videos · {test['scored_test_duration_sec']:.2f} confirmed seconds · confidence .5 / minimum duration .75 s", fontsize=10)
fig.savefig(OUT / "test_comparison.png", dpi=190, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
groups = validation["groups"]
names = [group["experiment"] for group in groups]
for ax, key, title in zip(axes, ["duration_macro_f1", "duration_coverage"], ["Time-weighted operating Macro-F1", "Prediction coverage over confirmed time"]):
    means = [group[key + "_mean"] for group in groups]
    errors = [group[key + "_std"] for group in groups]
    ax.bar(range(3), means, yerr=errors, capsize=5, color=["#8795A8", "#61A5AF", "#286F98"], width=.62)
    for i, group in enumerate(groups):
        values = [row[key] for row in group["runs"]]
        ax.scatter(i + np.array([-.06, 0, .06]), values, s=25, color="#243346", zorder=4)
    ax.set(xticks=range(3), xticklabels=["F0: baseline\n30 frames", "F1: improved policy\n30 frames", "F2: same F1 policy\n15 frames"],
           ylim=(0, 1.03), title=title)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
fig.suptitle("Validation selection: the same 132.67 confirmed seconds / 7 original videos")
fig.supxlabel("Three seeds per condition · dots show actual seed outcomes · input window accuracy is not directly compared", fontsize=10)
fig.savefig(OUT / "validation_ablation.png", dpi=190, bbox_inches="tight")
plt.close(fig)

class_comparison = []
for group in test["groups"]:
    per_seed = [json.loads((Path(row["evaluation"]) / "duration_metrics.json").read_text()) for row in group["runs"]]
    for label in ["block", "kick", "punch", "background"]:
        item = {"experiment": group["experiment"], "label": label, "support_sec": per_seed[0]["per_class"][label]["support_sec"]}
        for metric in ["precision", "recall", "f1"]:
            values = [result["per_class"][label][metric] for result in per_seed]
            item[metric + "_mean"], item[metric + "_std"] = float(np.mean(values)), float(np.std(values, ddof=0))
        class_comparison.append(item)

representative = ROOT / "runs" / selection["selected_experiment"] / f"seed_{selection['representative_seed']}"
report = {"dataset_qc": qc, "validation_groups": groups, "test_groups": test["groups"],
          "test_per_class_time_metrics": class_comparison,
          "frozen_selected_experiment": selection["selected_experiment"], "frozen_representative_seed": selection["representative_seed"],
          "search_settings": test["global_search_settings"],
          "representative_test_time_metrics": json.loads((representative / "test/duration_metrics.json").read_text()),
          "representative_test_window_event_metrics": json.loads((representative / "test/window_and_event_metrics.json").read_text()),
          "representative_learning_curves": str(representative / "learning_curves.png"),
          "selection_freeze_timestamp": selection["frozen_at_utc"],
          "metric_notes": ["Primary classification metrics integrate the same confirmed seconds, with unknown counted as errors.",
                           "Window counts, input length and quality acceptance differ, so conditional valid-window accuracy is not a direct comparison.",
                           "The representative checkpoint was selected on validation; all three frozen seeds are reported on test.",
                           "Test labels/settings/models were not changed after evaluation."]}
(OUT / "report_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
lines = ["# 동결된 최종 실험 결과", "",
         "검증 결과로 조건·검색 설정·대표 seed를 먼저 고정한 뒤 테스트를 평가했다. 테스트 결과에 맞춰 재학습하거나 설정을 바꾸지 않았다.", "",
         "| 구분 | 조건 | 시간 Macro-F1 | 시간 정확도 | 판정 coverage | 검색 Event F1 |",
         "|---|---|---:|---:|---:|---:|"]
for phase, source in [("Validation (.2초 검색)", groups), ("Test (.75초 검색)", test["groups"])]:
    for group in source:
        values = [f"{group[key+'_mean']:.4f} ± {group[key+'_std']:.4f}" for key, _ in metrics]
        lines.append(f"| {phase} | {group['experiment']} | " + " | ".join(values) + " |")
lines += ["", "시간 지표는 정답이 확정된 같은 시간 구간을 기준으로 계산했다. 검증은 7개 원본의 132.6667초, 테스트는 3개 원본의 258.0071초이다. 판정보류 시간도 오답으로 포함한다. 표준편차는 고정 분할에서 seed 42, 2026, 3407을 반복한 모집단 표준편차이다.", "",
          "F2를 선택한 이유는 검증 시간 Macro-F1 평균이 가장 높기 때문이다. 초기 최소 검색 길이 .2초에서는 F1의 Event F1이 F2보다 높았지만, 사전 선언한 주지표를 바꾸지 않았다. F2 안에서만 .2초와 .75초를 비교한 뒤 .75초를 고정했고, 최종 테스트에서는 F0와 F2 모두 같은 .75초를 사용했다.", "",
          "F0는 제공 MLP를 30프레임 입력으로 사용한다. F1은 균형 손실, 몸통 정규화와 진단에 따른 관절 품질 정책을 적용한다. F2는 F1에서 입력 길이만 15프레임으로 줄였으며 stride는 15프레임으로 유지했다. F2의 첫 번째 선형층 크기도 함께 줄어 파라미터 수가 달라지므로 이를 기록해야 한다.", "",
          "전처리 후 F0의 실제 학습 원본은 13개이며 막기 원본은 4개만 남았다. 같은 원본 자료에서 F1과 F2는 17개를 사용했고, F2의 막기·차기·지르기 원본 수는 7·8·9개이다. 기준선의 탈락 자료를 숨기지 않고 방법의 한계로 제시한다.", "",
          "대표 모델은 검증 기준으로 선택한 F2 seed 3407이다. 보고서에는 대표 모델 한 개의 결과와 3개 seed 평균을 구분해야 한다. 최종 모델에서도 혼동과 오검출이 남으므로 높은 유효창 정확도만 제시하지 않고 판정 범위와 검색 실패를 함께 설명한다.", ""]
(OUT / "final_results.md").write_text("\n".join(lines), encoding="utf-8")
print(OUT)
