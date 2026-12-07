"""Guard portable reruns from changing submitted evidence."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.reproduce_experiments import _copy_unchanged, _new_output, _same_arrays


class ReproductionTests(unittest.TestCase):
    def test_reproduction_cannot_write_in_or_above_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'submitted'
            source.mkdir()
            for target in (source, source / 'runs', root):
                with self.assertRaises(ValueError):
                    _new_output(source, target)
            self.assertEqual(_new_output(source, root / 'new_run'), root / 'new_run')

    def test_copy_checks_existing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / 'source.json', root / 'copy.json'
            source.write_text('{"frozen":true}')
            _copy_unchanged(source, target)
            _copy_unchanged(source, target)
            target.write_text('{"frozen":false}')
            with self.assertRaises(ValueError):
                _copy_unchanged(source, target)
            self.assertEqual(source.read_text(), '{"frozen":true}')

    def test_array_check_catches_changed_labels_and_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = root / 'a.npz', root / 'b.npz'
            data = {'X_train': np.ones((2, 15, 99), np.float32), 'y_train': np.array([0, 1], np.int64)}
            np.savez_compressed(a, **data)
            np.savez_compressed(b, **data)
            self.assertTrue(_same_arrays(a, b)['all_arrays_match'])
            data['y_train'][1] = 2
            np.savez_compressed(b, **data)
            with self.assertRaises(ValueError):
                _same_arrays(a, b)
            data['y_train'][1] = 1
            data['X_train'][0, 0, 0] = 100
            np.savez_compressed(b, **data)
            with self.assertRaises(ValueError):
                _same_arrays(a, b)


if __name__ == '__main__':
    unittest.main()
