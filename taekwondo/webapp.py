"""Local-only video search viewer; media is restricted to an explicit root."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles


def confined_path(raw_path: str, media_root: Path) -> Path:
    if not raw_path:
        raise HTTPException(404, "영상 경로가 등록되지 않았다.")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = media_root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(media_root.resolve()):
        raise HTTPException(403, "지정한 영상 폴더 밖의 파일에는 접근할 수 없다.")
    if not candidate.is_file():
        raise HTTPException(404, "로컬 파일이 없다. 영상 파일의 위치를 확인해야 한다.")
    return candidate


def create_app(results_dir: str | Path = "results/search", media_root: str | Path = ".") -> FastAPI:
    result_root = Path(results_dir).resolve()
    allowed_root = Path(media_root).resolve()
    assets = Path(__file__).resolve().parent.parent / "web"
    app = FastAPI(title="Taekwondo Action Search", docs_url=None, redoc_url=None)
    app.mount("/assets", StaticFiles(directory=assets), name="assets")

    def catalog():
        records = {}
        if result_root.exists():
            for path in sorted(result_root.rglob("*.json")):
                if not path.resolve().is_relative_to(result_root):
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if data.get("schema_version") != 1 or not isinstance(data.get("windows"), list):
                        continue
                    identity = hashlib.sha256(str(path.relative_to(result_root)).encode()).hexdigest()[:16]
                    records[identity] = (path, data)
                except (OSError, ValueError, AttributeError):
                    continue
        return records

    def get_record(identity: str):
        record = catalog().get(identity)
        if record is None:
            raise HTTPException(404, "분석 결과를 찾을 수 없다.")
        return record[1]

    def video_for(record):
        path = confined_path(record.get("video_path", ""), allowed_root)
        if path.suffix.lower() not in {".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv"}:
            raise HTTPException(400, "지원하지 않는 영상 파일 형식이다.")
        return path

    @app.get("/")
    def index():
        return FileResponse(assets / "index.html", media_type="text/html")

    @app.get("/annotate")
    def annotate():
        return FileResponse(assets / "annotate.html", media_type="text/html")

    @app.get("/api/videos")
    def videos():
        items = []
        for identity, (_, record) in catalog().items():
            try:
                video_for(record)
                available = True
            except HTTPException:
                available = False
            items.append({"id": identity, "video_id": record.get("video_id", identity),
                          "title": record.get("title") or record.get("video_id", identity),
                          "duration_sec": record.get("duration_sec", 0),
                          "segment_count": len(record.get("segments", [])), "video_available": available,
                          "model_name": record.get("model_name", "")})
        return {"videos": items}

    @app.get("/api/videos/{identity}/results")
    def results(identity: str):
        record = get_record(identity)
        public = {key: value for key, value in record.items() if key not in {"video_path", "metadata"}}
        public["metadata"] = {key: value for key, value in record.get("metadata", {}).items()
                              if not key.endswith("path")}
        return JSONResponse(public)

    @app.get("/api/videos/{identity}/media")
    def media(identity: str):
        path = video_for(get_record(identity))
        return FileResponse(path, content_disposition_type="inline")

    @app.get("/api/videos/{identity}/pose")
    def pose(identity: str):
        record = get_record(identity)
        path = confined_path(record.get("metadata", {}).get("keypoints_path", ""), allowed_root)
        if path.suffix.lower() != ".npz":
            raise HTTPException(400, "키포인트 파일 형식이 올바르지 않다.")
        with np.load(path, allow_pickle=False) as data:
            if "image_landmarks" not in data:
                raise HTTPException(404, "이 자료에는 영상 위에 표시할 2D 관절 좌표가 없다.")
            fps = float(data["fps"]) if "fps" in data else 30
            step = max(1, round(fps / 15))
            timestamps = data["timestamps"][::step]
            points = data["image_landmarks"][::step, :, :2]
            visibility = data["visibility"][::step] if "visibility" in data else np.ones(points.shape[:2])
            valid = np.isfinite(points).all(axis=2) & (visibility >= 0.5)
            points = np.nan_to_num(points, nan=-10, posinf=-10, neginf=-10)
            return {"timestamps": timestamps.round(4).tolist(), "points": points.round(4).tolist(),
                    "valid": valid.tolist()}

    @lru_cache(maxsize=128)
    def thumbnail_bytes(path_text: str, modified_ns: int, timestamp: float):
        try:
            import cv2
        except ImportError as exc:
            raise HTTPException(503, "미리보기를 만들려면 OpenCV가 필요하다.") from exc
        capture = cv2.VideoCapture(path_text)
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise HTTPException(404, "이 시각의 영상 프레임을 읽을 수 없다.")
        height, width = frame.shape[:2]
        frame = cv2.resize(frame, (320, max(1, round(height * 320 / width))))
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise HTTPException(500, "미리보기를 만들 수 없다.")
        return encoded.tobytes()

    @app.get("/api/videos/{identity}/thumbnail")
    def thumbnail(identity: str, at: float = Query(default=0, ge=0)):
        record = get_record(identity)
        path = video_for(record)
        if at > float(record.get("duration_sec", 0)) + 1:
            raise HTTPException(400, "영상 길이를 벗어난 시각이다.")
        content = thumbnail_bytes(str(path), path.stat().st_mtime_ns, round(at, 1))
        return Response(content, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    return app
