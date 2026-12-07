"""Re-run the frozen model on bundled test keypoints and open a readable report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import sys
import time
import webbrowser

from scripts.analyze_video import PROJECT_ROOT, load_selection, sha256
from taekwondo.data import read_manifest, resolve_path
from taekwondo.evaluation import (
    LABELS, aggregate_evaluations, evaluate_prediction, manifest_split_hash,
    read_annotations, validate_prediction_split, write_csv, write_json,
)
from taekwondo.predict import predict_video, save_result
from taekwondo.timeline_metrics import (
    aggregate_duration_metrics, duration_classification_metrics, plot_duration_confusion,
)

DISPLAY = {"block": "막기", "kick": "차기", "punch": "지르기", "background": "기타", "unknown": "판정 보류"}


def _percent(value):
    return f"{100 * value:.2f}%" if value is not None else "—"


def _table(headers, rows):
    head = "".join(f"<th scope='col'>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def write_html(path: Path, summary: dict):
    duration, events = summary["duration"], summary["window_and_event"]["events"]
    total = events["overall"]
    class_rows = []
    for label in LABELS:
        row = duration["per_class"][label]
        class_rows.append([DISPLAY[label], f"{row['support_sec']:.2f}초", _percent(row["precision"]),
                           _percent(row["recall"]), f"{row['f1']:.4f}"])
    event_rows = []
    for label in LABELS[:3]:
        row = events["per_class"][label]
        event_rows.append([DISPLAY[label], row["support"], row["true_positives"], row["false_positives"],
                           row["false_negatives"], f"{row['f1']:.4f}"])
    event_rows.append(["전체", total["support"], total["true_positives"], total["false_positives"],
                       total["false_negatives"], f"{total['f1']:.4f}"])
    video_rows = []
    for video in summary["per_video"]:
        row, event = video["duration"], video["events"]["overall"]
        video_rows.append([video["title"], f"{row['scored_duration_sec']:.2f}초", _percent(row["accuracy"]),
                           f"{row['macro_f1']:.4f}", _percent(row["coverage"]),
                           f"{event['true_positives']} / {event['false_positives']} / {event['false_negatives']}"])
    confusion = [[DISPLAY[label], *[f"{x:.2f}" for x in row]]
                 for label, row in zip(LABELS, duration["confusion_matrix_seconds"])]
    search = summary["provenance"]["search_settings"]
    identity = summary["provenance"]["model_identity"]
    model_name = f"{identity.get('experiment', '최종 모델')} · seed {identity.get('seed', '기록 없음')}"
    title = "태권도 동작 검색 — 모델 테스트 결과"
    html = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
:root{{font-family:system-ui,-apple-system,'Malgun Gothic',sans-serif;color:#17253a;background:#f3f6fa}}
body{{margin:0}}main{{max-width:1100px;margin:32px auto;padding:0 24px 48px}}h1{{font-size:30px;line-height:1.4;margin-bottom:12px}}
h2{{font-size:22px;margin:32px 0 12px}}p,li{{line-height:1.75}}.intro{{max-width:900px}}.badge{{display:inline-block;color:#126248;background:#e3f4ec;padding:5px 10px;border-radius:6px;font-weight:650}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:24px 0}}.card{{background:white;border:1px solid #d9e1ea;border-radius:10px;padding:18px}}.card strong{{display:block;font-size:30px;margin:8px 0}}
section{{background:white;border:1px solid #d9e1ea;border-radius:10px;padding:4px 22px 22px;margin-top:20px}}.table-wrap{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:15px}}th,td{{padding:12px 10px;border-bottom:1px solid #e1e7ef;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf3fa;color:#183859}}.note{{color:#45576e;font-size:14px}}a{{color:#075bb3}}code{{background:#edf2f8;padding:2px 5px;border-radius:4px}}.path{{overflow-wrap:anywhere}}details{{margin-top:16px}}summary{{cursor:pointer;font-weight:650}}footer{{margin-top:24px;color:#45576e}}
</style></head><body><main>
<span class="badge">실제 모델 추론과 정답 비교 완료</span>
<h1>{title}</h1>
<p class="intro">포함된 테스트 관절 자료 {duration['n_original_videos']}개를 <strong>{escape(model_name)}</strong>에 다시 입력하여 계산했다.
원본 MP4 없이 실행할 수 있다. 이 화면은 현재 대표 모델 1개의 결과이며, 보고서의 여러 seed 평균과는 구분한다.</p>
<div class="cards">
<div class="card">시간 기준 정확도<strong>{_percent(duration['accuracy'])}</strong>정답이 확인된 시간 중 맞힌 비율</div>
<div class="card">시간 기준 Macro-F1<strong>{duration['macro_f1']:.4f}</strong>막기·차기·지르기·기타의 F1 평균</div>
<div class="card">판정률<strong>{_percent(duration['coverage'])}</strong>평가 시간 중 판정 보류가 아닌 비율</div>
<div class="card">찾은 동작 구간<strong>{total['true_positives']} / {total['support']}</strong>정답 구간과 IoU 0.5 이상 일치</div>
</div>
<p>평가 시간은 <strong>{duration['scored_duration_sec']:.2f}초</strong>이다. 판정 보류는 정확도와 F1에서 오답으로 포함했다.
정답을 확정하지 못한 구간은 평가에서 제외했다.</p>
<section><h2>동작별 분류 결과</h2>
{_table(['동작','정답 시간','정밀도','재현율','F1'], class_rows)}
<p class="note">정밀도: 해당 동작으로 예측한 시간 중 맞힌 비율. 재현율: 실제 해당 동작 시간 중 찾아낸 비율. F1은 두 값을 함께 반영한다. 모든 값은 시간 길이를 기준으로 계산했다.</p>
</section>
<section><h2>검색 결과에서 찾은 구간과 놓친 구간</h2>
{_table(['동작','정답 구간','맞게 찾음 TP','잘못 찾음 FP','놓침 FN','검색 F1'],event_rows)}
<p class="note">같은 동작의 예측 구간과 정답 구간이 시간상 충분히 겹칠 때(IoU ≥ 0.5) 한 번씩 대응한다. 기타와 판정 보류는 검색 결과 목록에 넣지 않는다.</p>
</section>
<section><h2>영상별 결과</h2>
{_table(['영상','평가 시간','시간 정확도','시간 Macro-F1','판정률','검색 TP / FP / FN'],video_rows)}
</section>
<section><h2>어떤 동작과 혼동했는가</h2>
<p>행은 정답, 열은 모델의 예측이며 단위는 초이다.</p>
{_table(['정답 / 예측',*[DISPLAY[label] for label in LABELS],DISPLAY['unknown']],confusion)}
<p><a href="duration_confusion.png">혼동 행렬 이미지 열기</a></p>
</section>
<section><h2>결과를 다시 열거나 다른 기능 사용하기</h2>
<ul><li>이 결과는 <code>summary.html</code>을 더블 클릭하면 다시 열린다.</li>
<li>평가를 다시 실행하려면 프로젝트 폴더의 <code>Evaluate_Model.cmd</code>를 실행한다. 실행할 때마다 새 결과 폴더를 만든다.</li>
<li>원본 영상에서 검색 구간을 재생하려면 영상 파일을 준비한 뒤 <code>Open_Search.cmd</code>를 실행한다.</li>
<li>새 MP4를 분석하려면 파일을 <code>Analyze_Video.cmd</code> 위로 끌어 놓는다.</li></ul>
<p><a href="summary.json">전체 수치 JSON</a> · <a href="per_video.csv">영상별 CSV</a> · <a href="time_class_metrics.csv">동작별 분류 CSV</a> · <a href="event_metrics.csv">검색 지표 CSV</a></p>
<details><summary>실행 기록</summary><p>실행 시각(UTC): {escape(summary['provenance']['created_at_utc'])}<br>
사용 장치: {escape(summary['provenance']['device'])}<br>계산 시간: {summary['provenance']['elapsed_sec']:.1f}초<br>
검색 설정: 신뢰도 {search['confidence']}, 최소 길이 {search['min_duration_sec']}초, 병합 간격 {search['merge_gap_sec']}초</p>
<p class="path">모델 SHA256: {escape(summary['provenance']['checkpoint_sha256'])}</p>
<p class="path">결과 폴더: {escape(str(path.parent))}</p></details>
</section><footer>학습·모델 선택을 다시 수행하지 않았으며, 기존 실험 기록과 검색 결과 파일은 유지했다.</footer>
</main></body></html>"""
    path.write_text(html, encoding="utf-8")


def run_evaluation(model_config: Path, manifest_path: Path, annotations_path: Path,
                   output: Path | None = None, device: str = "cpu") -> Path:
    import torch

    start_time = time.perf_counter()
    torch.set_num_threads(2)
    selection = load_selection(PROJECT_ROOT, model_config.resolve())
    if "search_settings" in selection and selection["search_settings"] != selection["search"]:
        raise ValueError("최종 모델 설정의 search와 search_settings가 서로 다르다.")
    manifest = read_manifest(manifest_path, root=PROJECT_ROOT)
    test_rows = [row for row in manifest if row["split"] == "test"]
    if not test_rows:
        raise ValueError("manifest에 테스트 영상이 없다.")
    source_ids = [row["original_source_id"] for row in test_rows]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("테스트에 같은 원본 영상이 여러 번 포함되어 있다.")
    for row in test_rows:
        path = resolve_path(row["keypoints_path"], PROJECT_ROOT)
        if not path.is_file():
            raise FileNotFoundError(f"테스트 관절 파일이 없다: {path}")
    annotations = read_annotations(annotations_path)
    split_hash = manifest_split_hash(manifest)
    timestamp = datetime.now(timezone.utc)
    if output is None:
        output = PROJECT_ROOT / "runs" / ("evaluation_" + timestamp.strftime("%Y%m%d_%H%M%S_%f"))
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    evaluation_results, duration_results, per_video = [], [], []
    print("원본 MP4 없이 제공된 관절 자료로 최종 모델을 다시 평가한다.", flush=True)
    for index, row in enumerate(test_rows, 1):
        video_id = row["video_id"]
        print(f"[{index}/{len(test_rows)}] {row.get('title') or video_id}", flush=True)
        prediction = predict_video(selection["checkpoint_path"], resolve_path(row["keypoints_path"], PROJECT_ROOT),
                                   video_path=row["video_path"], video_id=video_id, device=device,
                                   **selection["search"])
        validate_prediction_split(prediction, split_hash)
        save_result(prediction, output / "predictions" / f"{video_id}.json")
        truth = [item for item in annotations if item["video_id"] == video_id]
        result = evaluate_prediction(prediction, truth, allow_partial_annotations=True,
                                     window_label_purity=prediction["metadata"]["preprocessing"]["label_purity"])
        duration = duration_classification_metrics(prediction, truth)
        evaluation_results.append(result)
        duration_results.append(duration)
        per_video.append({"video_id": video_id, "title": row.get("title") or video_id,
                          "duration": duration, "events": result["events"]})
    pooled = aggregate_evaluations(evaluation_results)
    duration = aggregate_duration_metrics(duration_results)
    provenance = {"created_at_utc": timestamp.isoformat(), "elapsed_sec": time.perf_counter() - start_time,
                  "checkpoint_sha256": sha256(selection["checkpoint_path"]),
                  "model_config_sha256": sha256(model_config), "manifest_sha256": sha256(manifest_path),
                  "annotations_sha256": sha256(annotations_path), "split_hash": split_hash,
                  "model_identity": {key: selection.get(key) for key in ["experiment", "seed", "checkpoint"]},
                  "search_settings": selection["search"], "device": prediction["metadata"]["device"],
                  "original_source_ids": source_ids, "model_rerun": True, "training_performed": False,
                  "mp4_required": False, "existing_outputs_modified": False}
    summary = {"schema_version": 1, "provenance": provenance, "duration": duration,
               "window_and_event": pooled, "per_video": per_video}
    write_json(output / "summary.json", summary)
    write_json(output / "duration_metrics.json", duration)
    write_json(output / "window_and_event_metrics.json", pooled)
    write_json(output / "per_video.json", evaluation_results)
    write_csv(output / "time_class_metrics.csv", [{"label": key, **value} for key, value in duration["per_class"].items()])
    write_csv(output / "event_metrics.csv", [{"label": key, **value} for key, value in pooled["events"]["per_class"].items()])
    write_csv(output / "window_predictions.csv", [item for result in evaluation_results for item in result["window_predictions"]])
    write_csv(output / "per_video.csv", [{"video_id": item["video_id"], "title": item["title"],
              "scored_duration_sec": item["duration"]["scored_duration_sec"], "time_accuracy": item["duration"]["accuracy"],
              "time_macro_f1": item["duration"]["macro_f1"], "coverage": item["duration"]["coverage"],
              **{key: item["events"]["overall"][key] for key in ["true_positives", "false_positives", "false_negatives", "f1"]}}
              for item in per_video])
    plot_duration_confusion(duration["confusion_matrix_seconds"], output / "duration_confusion.png")
    report = output / "summary.html"
    write_html(report, summary)
    print(f"완료: 정확도 {_percent(duration['accuracy'])}, 시간 Macro-F1 {duration['macro_f1']:.4f}")
    print(f"결과 파일: {report}", flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="최종 모델로 테스트 자료를 다시 추론하고 한국어 결과 화면을 연다. MP4는 필요하지 않다.")
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs/final_model.json")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/manifest.csv")
    parser.add_argument("--annotations", type=Path, default=PROJECT_ROOT / "data/annotations/segments.csv")
    parser.add_argument("--output", type=Path, help="새로 만들 결과 폴더. 이미 존재하는 폴더는 덮어쓰지 않는다.")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--no-open", action="store_true", help="계산 후 브라우저를 자동으로 열지 않는다.")
    args = parser.parse_args(argv)
    try:
        report = run_evaluation(args.model_config, args.manifest, args.annotations, args.output, args.device)
        if not args.no_open and not webbrowser.open(report.as_uri()):
            print("브라우저가 열리지 않았다면 위 summary.html 파일을 더블 클릭한다.")
        return 0
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        print(f"평가를 실행할 수 없다: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("평가를 종료했다.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
