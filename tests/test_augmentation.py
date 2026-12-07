import unittest

import numpy as np
import torch
from torch import nn

from taekwondo.training import (
    MIRROR_JOINTS, _make_loader, _run_epoch, augment_skeleton_batch,
    resolve_config, transform_skeleton_batch,
)


class SkeletonAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.source = torch.randn(4, 15, 99, generator=torch.Generator().manual_seed(7))
        self.config = {"mirror_probability": .5, "yaw_degrees": 15.0}

    def test_anatomical_mirror_is_an_involution(self):
        mask, angles = torch.ones(4, dtype=torch.bool), torch.zeros(4)
        reflected = transform_skeleton_batch(self.source, mask, angles)
        restored = transform_skeleton_batch(reflected, mask, angles)
        torch.testing.assert_close(restored, self.source, rtol=0, atol=0)
        original, mirror = self.source.reshape(4, 15, 33, 3), reflected.reshape(4, 15, 33, 3)
        for left, right in ((1, 4), (11, 12), (15, 16), (23, 24), (25, 26), (31, 32)):
            torch.testing.assert_close(mirror[:, :, left, 0], -original[:, :, right, 0], rtol=0, atol=0)
            torch.testing.assert_close(mirror[:, :, left, 1:], original[:, :, right, 1:], rtol=0, atol=0)

    def test_distances_and_temporal_transform_are_preserved(self):
        points = self.source[:, :1].expand(-1, 15, -1).clone()
        mirror = torch.tensor([False, True, False, True])
        result = transform_skeleton_batch(points, mirror, torch.tensor([-.2, .25, .1, -.1]))
        torch.testing.assert_close(result, result[:, :1].expand_as(result), rtol=0, atol=0)
        original = points[:, 0].reshape(4, 33, 3)
        permuted = original.clone()
        permuted[mirror] = original[mirror][:, list(MIRROR_JOINTS)]
        transformed = result[:, 0].reshape(4, 33, 3)
        torch.testing.assert_close(torch.cdist(transformed, transformed), torch.cdist(permuted, permuted),
                                   rtol=2e-5, atol=1e-3)
        torch.testing.assert_close(transformed[..., 1], permuted[..., 1], rtol=0, atol=0)

    def test_seeded_augmentation_does_not_mutate_inputs(self):
        unchanged = self.source.clone()
        first = augment_skeleton_batch(self.source, self.config, torch.Generator().manual_seed(42))
        repeat = augment_skeleton_batch(self.source, self.config, torch.Generator().manual_seed(42))
        other = augment_skeleton_batch(self.source, self.config, torch.Generator().manual_seed(2026))
        torch.testing.assert_close(first, repeat, rtol=0, atol=0)
        self.assertFalse(torch.equal(first, other))
        torch.testing.assert_close(self.source, unchanged, rtol=0, atol=0)

    def test_disabled_setting_preserves_config_input_and_rng(self):
        self.assertEqual(resolve_config(), resolve_config({"augmentation": None}))
        self.assertNotIn("augmentation", resolve_config())
        generator = torch.Generator().manual_seed(42)
        state = generator.get_state().clone()
        for settings in (None, {"mirror_probability": 0.0, "yaw_degrees": 0.0}):
            self.assertIs(augment_skeleton_batch(self.source, settings, generator), self.source)
            self.assertTrue(torch.equal(generator.get_state(), state))

    def test_unsupported_features_and_invalid_settings_fail(self):
        with self.assertRaisesRegex(ValueError, "99"):
            transform_skeleton_batch(torch.zeros(2, 15, 198), [False, False], [0, 0])
        for config in ({"mirror_probability": 1.1}, {"yaw_degrees": float("nan")},
                       {"mirror_probability": True}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                resolve_config({"augmentation": config})

    def test_optimizer_steps_augmented_but_evaluation_inputs_unchanged(self):
        class Recorder(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(15 * 99, 4)
                self.seen = []

            def forward(self, x):
                self.seen.append(x.detach().cpu().clone())
                return self.linear(x.flatten(1))

        arrays = {"X": self.source.numpy(), "y": np.arange(4, dtype=np.int64)}
        model = Recorder()
        optimizer = torch.optim.SGD(model.parameters(), lr=.001)
        _run_epoch(model, _make_loader(arrays, 4, False, 42), torch.device("cpu"), None,
                   optimizer, self.config, torch.Generator().manual_seed(42))
        self.assertFalse(torch.equal(model.seen[-1], self.source))
        _run_epoch(model, _make_loader(arrays, 4, False, 42), torch.device("cpu"), None)
        torch.testing.assert_close(model.seen[-1], self.source, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "only during optimizer"):
            _run_epoch(model, _make_loader(arrays, 4, False, 42), torch.device("cpu"), None,
                       augmentation=self.config, augmentation_generator=torch.Generator().manual_seed(42))


if __name__ == "__main__":
    unittest.main()
