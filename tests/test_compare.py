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
        self.assertTrue((self.root / 'comparison/per_class_delta.csv').is_file())
        self.assertEqual(result['class_comparison'][0]['baseline_fp'], 1)
        self.assertEqual(result['class_comparison'][0]['candidate_fp'], 0)
        self.assertEqual(result['class_comparison'][1]['delta_iou'], 1.0)

    def test_named_and_legacy_reports(self):
        path = self.baseline / 'protocol.json'
        data = json.loads(path.read_text())
        data.pop('class_names', None)
        path.write_text(json.dumps(data))
        self.change_json('protocol.json', lambda data: data.update(class_names=['背景', '行人']))
        result = compare(self.baseline, self.candidate, self.root / 'named')
        self.assertEqual(result['class_comparison'][1]['class_name'], '行人')
        self.assertEqual(result['class_names_available'], {'baseline': False, 'candidate': True})

    def test_rejects_reordered_names(self):
        path = self.baseline / 'protocol.json'
        data = json.loads(path.read_text())
        data['class_names'] = ['background', 'person']
        path.write_text(json.dumps(data))
        self.change_json('protocol.json', lambda data: data.update(class_names=['person', 'background']))
        with self.assertRaisesRegex(ValueError, 'ID ordering'):
            compare(self.baseline, self.candidate, self.root / 'out')

    def test_rejects_invalid_names_in_report(self):
        self.change_json('protocol.json', lambda data: data.update(class_names=['only-one']))
        with self.assertRaisesRegex(ValueError, 'class_names'):
            compare(self.baseline, self.candidate, self.root / 'out')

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

    def test_legacy_ignore_lists_match_by_label(self):
        path = self.baseline / 'protocol.json'
        protocol = json.loads(path.read_text())
        protocol['ignore_indices'] = [255, 254, 255]
        path.write_text(json.dumps(protocol))
        self.change_json('protocol.json', lambda data: data.update(ignore_indices=[254, 255]))
        result = compare(self.baseline, self.candidate, self.root / 'out')
        self.assertEqual(result['dataset_delta']['pixel_accuracy'], 0.5)

    def test_rejects_misfiled_manifest_with_swapped_targets(self):
        gt, pred = self.root / 'gt', self.root / 'pred'
        reports = []
        # The two reports have the same valid pixel counts and pooled target counts.
        for index, labels in enumerate(((0, 1), (1, 0))):
            for name, label in zip(('a.png', 'b.png'), labels):
                Image.new('L', (1, 1), label).save(gt / name)
                Image.new('L', (1, 1), 0).save(pred / name)
            report = self.root / f'report-{index}'
            evaluate(pred, gt, report, 2)
            reports.append(report)
        (reports[1] / 'manifest.json').write_bytes((reports[0] / 'manifest.json').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Ground-truth class counts differ: a'):
            compare(*reports, self.root / 'out')
        self.assertFalse((self.root / 'out').exists())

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
