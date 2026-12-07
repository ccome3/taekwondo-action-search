"""File ingestion and orchestration checks; no real video/model evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from scripts.analyze_video import analyze, load_selection, main, prepare_video, sha256
from taekwondo.webapp import create_app


class LocalWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.project = self.folder / "프로젝트 폴더"
        self.project.mkdir()
        self.source = self.folder / "새 영상 with spaces.mp4"
        self.source.write_bytes(b"software fixture, not a real video")
        self.checkpoint = self.project / "model.pt"
        self.checkpoint.write_bytes(b"software fixture, not model weights")
        self.settings = {"schema_version": 1, "status": "frozen", "checkpoint": "model.pt",
                         "checkpoint_sha256": sha256(self.checkpoint),
                         "search": {"confidence": .65, "min_duration_sec": .3, "merge_gap_sec": .1}}
        self.pointer = self.project / "selection.json"
        self.pointer.write_text(json.dumps(self.settings))

    def tearDown(self):
        self.temp.cleanup()

    def test_pending_model_stops_before_video_ingestion(self):
        self.pointer.write_text('{"schema_version": 1, "status": "pending"}')
        with patch("scripts.analyze_video.PROJECT_ROOT", self.project), patch("scripts.analyze_video.analyze") as runner:
            code = main([str(self.source), "--model-config", str(self.pointer), "--no-serve"])
        self.assertEqual(code, 1)
        runner.assert_not_called()
        self.assertFalse((self.project / "data").exists())

    def test_selected_checkpoint_hash_and_confinement_are_enforced(self):
        selected = load_selection(self.project, self.pointer)
        self.assertEqual(selected["checkpoint_path"], self.checkpoint)
        self.checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            load_selection(self.project, self.pointer)
        self.settings["checkpoint"] = str(self.source)
        self.settings["checkpoint_sha256"] = sha256(self.source)
        self.pointer.write_text(json.dumps(self.settings))
        with self.assertRaisesRegex(ValueError, "프로젝트 안"):
            load_selection(self.project, self.pointer)

    def test_unicode_and_space_path_is_copied_once_and_source_remains_independent(self):
        prepared, identity = prepare_video(self.source, self.project)
        first_bytes = self.source.read_bytes()
        self.assertEqual(prepared.read_bytes(), first_bytes)
        self.assertTrue(prepared.is_relative_to(self.project))
        self.assertEqual(prepare_video(self.source, self.project), (prepared, identity))
        self.source.write_bytes(b"user edited the source")
        self.assertEqual(prepared.read_bytes(), first_bytes)
        changed, changed_id = prepare_video(self.source, self.project)
        self.assertNotEqual(changed_id, identity)
        self.assertNotEqual(changed, prepared)

    def test_project_video_is_not_copied_and_modified_cached_copy_is_rejected(self):
        prepared, identity = prepare_video(self.source, self.project)
        self.assertEqual(prepare_video(prepared, self.project), (prepared, identity))
        prepared.write_bytes(b"modified import")
        with self.assertRaisesRegex(ValueError, "내용이 바뀌었다"):
            prepare_video(self.source, self.project)

    def test_orchestration_uses_frozen_settings_and_serves_confined_import(self):
        selected = load_selection(self.project, self.pointer)
        result = {"schema_version": 1, "video_id": "unit", "windows": [], "segments": [],
                  "metadata": {}, "duration_sec": 1}
        with patch("scripts.p1_create_raw_keypoints.extract_3d_keypoints") as extractor, \
                patch("taekwondo.predict.predict_video", return_value=result) as predictor:
            output = analyze(self.source, selected, self.project, "cpu")
        self.assertEqual(extractor.call_count, 1)
        for key, value in self.settings["search"].items():
            self.assertEqual(predictor.call_args.kwargs[key], value)
        self.assertEqual(predictor.call_args.kwargs["device"], "cpu")
        saved = json.loads(output.read_text())
        self.assertFalse(Path(saved["video_path"]).is_absolute())
        self.assertFalse(Path(saved["metadata"]["keypoints_path"]).is_absolute())
        self.assertEqual(saved["title"], self.source.stem)
        with TestClient(create_app(output.parent, self.project)) as client:
            catalog = client.get("/api/videos").json()["videos"]
            self.assertTrue(catalog[0]["video_available"])
            response = client.get(f"/api/videos/{catalog[0]['id']}/media", headers={"Range": "bytes=0-7"})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, self.source.read_bytes()[:8])


if __name__ == "__main__":
    unittest.main()
