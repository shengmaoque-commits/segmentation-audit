import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from segmentation_audit.cli import evaluate
from segmentation_audit.compare import compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        gt, pred = self.root / 'gt', self.root / 'pred'
        gt.mkdir()
        pred.mkdir()
        Image.fromarray(np.array([[0, 1]], dtype=np.uint8)).save(gt / 'a.png')
        Image.fromarray(np.array([[0, 0]], dtype=np.uint8)).save(pred / 'a.png')
        self.baseline, self.candidate = self.root / 'baseline', self.root / 'candidate'
        evaluate(pred, gt, self.baseline, 2)
        Image.fromarray(np.array([[0, 1]], dtype=np.uint8)).save(pred / 'a.png')
        evaluate(pred, gt, self.candidate, 2)
        (gt / 'a.png').unlink()
        (pred / 'a.png').unlink()

    def test_compare_after_masks_are_removed(self):
        result = compare(self.baseline, self.candidate, self.root / 'comparison')
        self.assertEqual(result['dataset_delta']['miou'], 0.75)
        self.assertEqual(result['dataset_delta']['pixel_accuracy'], 0.5)
        self.assertTrue((self.root / 'comparison/per_image_delta.csv').is_file())

    def change_json(self, filename, edit):
        path = self.candidate / filename
        data = json.loads(path.read_text())
        edit(data)
        path.write_text(json.dumps(data))

    def test_rejects_changed_ground_truth(self):
        self.change_json('manifest.json', lambda data: data[0].update(target_sha256='different'))
        with self.assertRaisesRegex(ValueError, 'ground-truth hashes'):
            compare(self.baseline, self.candidate, self.root / 'out')

    def test_rejects_protocol_mismatch(self):
        self.change_json('protocol.json', lambda data: data.update(ignore_indices=[254]))
        with self.assertRaisesRegex(ValueError, 'protocols differ'):
            compare(self.baseline, self.candidate, self.root / 'out')

    def test_rejects_inconsistent_summary(self):
        self.change_json('summary.json', lambda data: data.update(miou=0.123))
        with self.assertRaisesRegex(ValueError, 'Summary does not match'):
            compare(self.baseline, self.candidate, self.root / 'out')

    def test_undefined_metrics_remain_undefined(self):
        gt, pred = self.root / 'gt', self.root / 'pred'
        for folder in (gt, pred):
            Image.fromarray(np.array([[255]], dtype=np.uint8)).save(folder / 'a.png')
        empty = self.root / 'empty'
        evaluate(pred, gt, empty, 2)
        result = compare(empty, empty, self.root / 'out')
        self.assertIsNone(result['dataset_delta']['miou'])
        self.assertIsNone(result['dataset_delta']['pixel_accuracy'])


if __name__ == '__main__':
    unittest.main()
