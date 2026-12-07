"""Synthetic unit fixtures check retrieval logic, not measured model performance."""
import json
import tempfile
import unittest

import numpy as np
from pathlib import Path

from fastapi.testclient import TestClient
from taekwondo.predict import build_timeline, merge_segments, save_result
from taekwondo.webapp import create_app


def window(start, end, probabilities, valid=True):
    return {"start_sec": start, "end_sec": end, "probabilities": probabilities, "valid": valid}


class SearchTimelineTest(unittest.TestCase):
    def test_overlapping_windows_average_not_double_count(self):
        timeline = build_timeline([window(0, 1, [1, 0, 0, 0]), window(.5, 1.5, [0, 1, 0, 0])], 1.5)
        self.assertEqual([(x["start_sec"], x["end_sec"]) for x in timeline], [(0, .5), (.5, 1), (1, 1.5)])
        self.assertEqual(timeline[1]["probabilities"], [.5, .5, 0, 0])

    def test_missing_pose_abstains_never_background(self):
        timeline = build_timeline([window(0, 1, [0, 0, 0, 0], False)], 1)
        self.assertEqual(timeline[0]["label"], "unknown")
        self.assertEqual(merge_segments(timeline), [])

    def test_scene_cut_splits_identical_labels(self):
        timeline = build_timeline([window(0, 2, [1, 0, 0, 0])], 2, cuts=[1])
        segments = merge_segments(timeline)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0]["end_sec"], 1)

    def test_unknown_gap_never_merged(self):
        timeline = build_timeline([window(0, 1, [1, 0, 0, 0]), window(1.1, 2.1, [1, 0, 0, 0])], 2.1)
        segments = merge_segments(timeline, merge_gap_sec=.5)
        self.assertEqual(len(segments), 2)

    def test_short_background_gap_can_merge(self):
        timeline = build_timeline([window(0, 1, [1, 0, 0, 0]), window(1, 1.1, [0, 0, 0, 1]),
                                   window(1.1, 2.1, [1, 0, 0, 0])], 2.1)
        self.assertEqual(len(merge_segments(timeline, merge_gap_sec=.2)), 1)
        self.assertEqual(len(merge_segments(timeline, merge_gap_sec=0)), 2)

    def test_partial_extraction_keeps_full_source_duration(self):
        from taekwondo.predict import _source_metadata
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'partial.npz'
            timestamps = 60 + np.arange(900) / 30
            np.savez(path, timestamps=timestamps, fps=30., cuts=np.zeros(900, bool),
                     metadata_json=json.dumps({'full_video_duration_sec': 600}))
            duration, cuts, analyzed_range = _source_metadata(path)
            self.assertEqual(duration, 600)
            self.assertEqual(analyzed_range, (60, 90))
            self.assertEqual(cuts, [])
            timeline = build_timeline([window(60, 61, [1, 0, 0, 0])], duration)
            self.assertEqual(timeline[-1]['end_sec'], 600)
            self.assertEqual(timeline[-1]['label'], 'unknown')

    def test_empty_predictions_remain_unknown(self):
        timeline = build_timeline([], 2)
        self.assertEqual(timeline[0]["label"], "unknown")
        self.assertEqual(merge_segments(timeline), [])


class InferenceIntegrationTest(unittest.TestCase):
    def test_checkpoint_and_real_window_builder_keep_abstention_and_time(self):
        import torch
        from taekwondo.models import build_model
        from taekwondo.preprocessing import resolve_config
        from taekwondo.predict import predict_video
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Synthetic poses and random weights test interfaces only.
            points = np.random.default_rng(8).normal(0, .15, (90, 33, 3)).astype(np.float32)
            points[:, 11:13, 1] = .5
            points[:, 23:25, 1] = 0
            visibility = np.ones((90, 33), np.float32)
            points[35:55] = np.nan
            visibility[35:55] = 0
            cuts = np.zeros(90, bool)
            cuts[0] = True
            np.savez(root / 'unit_pose.npz', positions=points, timestamps=np.arange(90) / 30,
                     visibility=visibility, cuts=cuts, fps=30., metadata_json='{}')
            config = {'architecture': 'mlp', 'input_features': 99, 'sequence_length': 30, 'num_classes': 4}
            model = build_model(config)
            torch.save({'state_dict': model.state_dict(), 'model_config': config,
                        'preprocessing': resolve_config(), 'labels': ['block', 'kick', 'punch', 'background']},
                       root / 'unit_untrained.pth')
            result = predict_video(root / 'unit_untrained.pth', root / 'unit_pose.npz', confidence=0)
            self.assertEqual(len(result['windows']), 5)
            self.assertEqual(result['metadata']['valid_window_count'], 2)
            self.assertEqual(result['duration_sec'], 3)
            self.assertTrue(all(w['label'] == 'unknown' for w in result['windows'] if not w['valid']))
            self.assertTrue(all(w['label'] != 'unknown' for w in result['windows'] if w['valid']))


class WebAppTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.results = self.root / 'results'
        self.results.mkdir()
        self.media = self.root / 'media'
        self.media.mkdir()
        self.video = self.media / 'fixture.mp4'
        self.video.write_bytes(b'0123456789abcdef')
        self.result = {"schema_version": 1, "video_id": "unit_fixture", "video_path": "fixture.mp4",
                       "duration_sec": 1, "windows": [], "segments": [], "labels": ["block", "kick", "punch", "background"],
                       "model_name": "unit_fixture_only", "metadata": {}}
        save_result(self.result, self.results / 'fixture.json')
        self.client = TestClient(create_app(self.results, self.media))
        self.identity = self.client.get('/api/videos').json()['videos'][0]['id']

    def tearDown(self):
        self.temp.cleanup()

    def test_static_and_result_endpoints(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/assets/app.js').status_code, 200)
        self.assertEqual(self.client.get('/annotate').status_code, 200)
        data = self.client.get(f'/api/videos/{self.identity}/results').json()
        self.assertNotIn('video_path', data)
        self.assertEqual(data['video_id'], 'unit_fixture')

    def test_html5_range_reads(self):
        response = self.client.get(f'/api/videos/{self.identity}/media', headers={'Range': 'bytes=3-7'})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, b'34567')
        self.assertEqual(response.headers['content-range'], 'bytes 3-7/16')

    def test_media_root_escape_rejected(self):
        outside = self.root / 'outside.mp4'
        outside.write_bytes(b'outside')
        self.result['video_path'] = str(outside)
        save_result(self.result, self.results / 'fixture.json')
        response = self.client.get(f'/api/videos/{self.identity}/media')
        self.assertEqual(response.status_code, 403)

    def test_unknown_identity_is_404(self):
        self.assertEqual(self.client.get('/api/videos/not-a-video/media').status_code, 404)


if __name__ == '__main__':
    unittest.main()
