"""Run local video ingestion, pose extraction, search, and the viewer."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_selection(project_root: Path, config_path: Path) -> dict:
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.get("schema_version") != 1 or settings.get("status") != "frozen":
        raise ValueError("최종 모델이 아직 확정되지 않았다. 최종 모델이 포함된 제출용 버전이 필요하다.")
    raw_checkpoint = settings.get("checkpoint")
    if not isinstance(raw_checkpoint, str) or not raw_checkpoint:
        raise ValueError("최종 모델 경로가 확정되지 않았다.")
    checkpoint = (project_root / raw_checkpoint).resolve()
    if not checkpoint.is_relative_to(project_root.resolve()) or not checkpoint.is_file():
        raise ValueError("최종 모델 파일이 프로젝트 안에 없다. 압축을 모두 해제했는지 확인해야 한다.")
    expected = settings.get("checkpoint_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or sha256(checkpoint) != expected:
        raise ValueError("최종 모델 파일의 SHA256이 확정 기록과 다르다.")
    search = settings.get("search", {})
    required = {"confidence", "min_duration_sec", "merge_gap_sec"}
    if not isinstance(search, dict) or set(search) != required or not all(isinstance(search[k], (int, float))
                                        and math.isfinite(search[k]) for k in required):
        raise ValueError("확정된 검색 설정이 없거나 올바르지 않다.")
    if not 0 <= search["confidence"] <= 1 or min(search["min_duration_sec"], search["merge_gap_sec"]) < 0:
        raise ValueError("검색 신뢰도 또는 구간 길이 설정이 올바르지 않다.")
    return {**settings, "checkpoint_path": checkpoint}


def prepare_video(source: Path, project_root: Path) -> tuple[Path, str]:
    source = source.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("읽을 수 있는 로컬 영상 파일을 지정해야 한다. MP4 형식을 권장한다.")
    digest = sha256(source)
    video_id = "local_" + digest[:20]
    if source.is_relative_to(project_root.resolve()):
        return source, video_id
    folder = project_root / "data" / "videos" / "imported"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (video_id + source.suffix.lower())
    if destination.exists():
        if sha256(destination) != digest:
            raise ValueError(f"이전에 복사한 영상 내용이 바뀌었다: {destination}")
        return destination, video_id
    print("프로젝트 밖의 영상을 재생 폴더로 복사한다. 원본은 수정하지 않는다.", flush=True)
    descriptor, temporary = tempfile.mkstemp(prefix=video_id + "_", suffix=".part", dir=folder)
    os.close(descriptor)
    try:
        shutil.copyfile(source, temporary)
        if sha256(Path(temporary)) != digest:
            raise ValueError("영상 복사 중 내용이 바뀌었다. 원본을 저장한 뒤 다시 실행해야 한다.")
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination, video_id


def analyze(source: Path, selection: dict, project_root: Path, device: str = "auto") -> Path:
    from scripts.p1_create_raw_keypoints import extract_3d_keypoints
    from taekwondo.predict import predict_video, save_result

    title = source.stem
    video, video_id = prepare_video(source, project_root)
    keypoints = project_root / "data" / "raw_keypoints" / (video_id + ".npz")
    print("[1/2] 관절을 추출한다. 영상 길이에 따라 시간이 걸릴 수 있다.", flush=True)
    extract_3d_keypoints(video, keypoints, model_complexity=1, smooth_landmarks=False, max_width=640)
    print("[2/2] 확정 모델로 동작 구간을 검색한다.", flush=True)
    result = predict_video(selection["checkpoint_path"], keypoints, video_path=video,
                           video_id=video_id, device=device, **selection["search"])
    result["title"] = title
    result["video_path"] = video.relative_to(project_root).as_posix()
    result["metadata"]["keypoints_path"] = keypoints.relative_to(project_root).as_posix()
    result["metadata"]["selection_status"] = "frozen"
    output = project_root / "results" / "search" / (video_id + ".json")
    save_result(result, output)
    print(f"검색 구간 {len(result['segments'])}개를 저장했다: {output}", flush=True)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="로컬 영상 하나를 분석하고 태권도 동작 검색 화면을 연다.")
    parser.add_argument("video", nargs="?", type=Path, help="MP4 경로. 공백이 있으면 큰따옴표로 감싼다.")
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs" / "final_model.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-serve", action="store_true", help="분석 결과만 저장한다.")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.port <= 65535:
            raise ValueError("포트 번호는 1~65535 범위여야 한다.")
        selection = load_selection(PROJECT_ROOT, args.model_config.resolve())
        source = args.video
        if source is None:
            raw = input("분석할 영상 파일의 전체 경로를 붙여 넣고 Enter: ").strip().strip('"')
            if not raw:
                raise ValueError("영상 경로를 입력하지 않았다.")
            source = Path(raw)
        analyze(source.resolve(), selection, PROJECT_ROOT, args.device)
        if not args.no_serve:
            from scripts.serve import run_viewer

            return run_viewer(PROJECT_ROOT / "results" / "search", PROJECT_ROOT,
                              args.port, not args.no_browser)
        return 0
    except (ValueError, OSError, ImportError, EOFError) as exc:
        print(f"실행할 수 없다: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("실행을 종료했다.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
