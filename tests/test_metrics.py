import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from segmentation_audit.cli import evaluate, read_mask
from segmentation_audit.metrics import confusion_matrix, summarize, validate_class_names


class MetricsTest(unittest.TestCase):
    def test_class_name_validation(self):
        for names in (['a'], ['a', 'a'], ['', 'b'], [1, 'b'], 'ab'):
            with self.subTest(names=names), self.assertRaises(ValueError):
                validate_class_names(names, 2)
        validate_class_names(['背景', '行人'], 2)
        validate_class_names(None, 2)
    def test_hand_computed_matrix(self):
        gt = np.array([[0, 1, 1], [2, 2, 255]])
        pred = np.array([[0, 1, 2], [1, 2, 999]])
        cm = confusion_matrix(gt, pred, 3)
        np.testing.assert_array_equal(cm, [[1, 0, 0], [0, 1, 1], [0, 1, 1]])
        result = summarize(cm)
        self.assertEqual(result['valid_pixels'], 5)
        self.assertAlmostEqual(result['pixel_accuracy'], 3 / 5)
        self.assertAlmostEqual(result['miou'], 5 / 9)
        self.assertAlmostEqual(result['foreground_miou'], 1 / 3)

    def test_absent_and_empty_conventions(self):
        cm = np.diag([2, 0, 0])
        excluded = summarize(cm)
        self.assertEqual(excluded['class_iou'], [1.0, None, None])
        self.assertEqual(excluded['miou'], 1.0)
        self.assertIsNone(excluded['foreground_miou'])
        self.assertAlmostEqual(summarize(cm, absent='zero')['miou'], 1 / 3)
        empty = summarize(np.zeros((3, 3), dtype=int))
        self.assertIsNone(empty['miou'])
        self.assertIsNone(empty['pixel_accuracy'])
        self.assertEqual(summarize(np.zeros((3, 3), dtype=int), absent='zero')['miou'], 0)

    def test_all_ignored(self):
        cm = confusion_matrix(np.array([[255]]), np.array([[-99]]), 2)
        self.assertEqual(int(cm.sum()), 0)

    def test_rejects_shape_dtype_and_invalid_labels(self):
        for gt, pred in [(np.zeros((2, 2), int), np.zeros((1, 2), int)),
                         (np.zeros((1, 1), float), np.zeros((1, 1), int)),
                         (np.array([[2]]), np.array([[0]])),
                         (np.array([[0]]), np.array([[2]]))]:
            with self.subTest(gt=gt, pred=pred), self.assertRaises(ValueError):
                confusion_matrix(gt, pred, 2)


class DirectoryTest(unittest.TestCase):
    def test_one_bit_binary_masks(self):
        for root in (self.gt, self.pred):
            image = Image.new('1', (3, 1))
            image.putdata([0, 1, 1])
            image.save(root / 'binary.png')
        decoded = read_mask(self.gt / 'binary.png')
        self.assertEqual(decoded.dtype, np.uint8)
        np.testing.assert_array_equal(decoded, [[0, 1, 1]])
        result = evaluate(self.pred, self.gt, self.root / 'binary-report', 2)
        self.assertEqual(result['confusion_matrix'], [[1, 0], [0, 2]])
        self.assertEqual(result['miou'], 1.0)

    def test_class_names_are_saved(self):
        for root in (self.gt, self.pred):
            self.save(root, 'a.png', [[0, 1]])
        out = self.root / 'named-report'
        evaluate(self.pred, self.gt, out, 2, class_names=['背景', '行人'])
        protocol = json.loads((out / 'protocol.json').read_text())
        self.assertEqual(protocol['class_names'], ['背景', '行人'])
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pred = self.root / 'pred'
        self.gt = self.root / 'gt'
        self.pred.mkdir()
        self.gt.mkdir()

    def save(self, root, name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(data, dtype=np.uint8)).save(path)

    def test_pooled_metrics_and_complete_reports(self):
        for root in (self.pred, self.gt):
            self.save(root, 'nested/a.png', [[1, 1], [1, 1]])
        self.save(self.gt, 'b.png', [[1]])
        self.save(self.pred, 'b.png', [[0]])
        out = self.root / 'report'
        result = evaluate(self.pred, self.gt, out, 2)
        self.assertAlmostEqual(result['miou'], 0.4)
        rows = [json.loads(line) for line in (out / 'per_image.jsonl').read_text().splitlines()]
        self.assertAlmostEqual(sum(row['miou'] for row in rows) / 2, 0.5)
        np.testing.assert_array_equal(sum(np.array(row['confusion_matrix']) for row in rows),
                                      result['confusion_matrix'])
        with (out / 'per_image.csv').open(newline='') as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)
        self.assertEqual(len(json.loads((out / 'manifest.json').read_text())), 2)
        self.assertEqual(json.loads((out / 'protocol.json').read_text())['num_classes'], 2)
        self.assertEqual(json.loads((out / 'summary.json').read_text()), result)

    def test_ignore_generator_applies_to_every_image(self):
        for name in ('a.png', 'b.png'):
            self.save(self.gt, name, [[0, 1]])
            self.save(self.pred, name, [[0, 0]])
        out = self.root / 'report'
        result = evaluate(self.pred, self.gt, out, 2, ignore_indices=iter([255, 1, 1]))
        self.assertEqual(result['valid_pixels'], 2)
        self.assertEqual(result['pixel_accuracy'], 1.0)
        self.assertEqual(json.loads((out / 'protocol.json').read_text())['ignore_indices'], [1, 255])

    def test_mismatch_and_duplicate_stems_fail(self):
        self.save(self.pred, 'a.png', [[0]])
        self.save(self.gt, 'b.png', [[0]])
        with self.assertRaisesRegex(ValueError, 'pairing mismatch'):
            evaluate(self.pred, self.gt, self.root / 'report', 2)
        self.save(self.pred, 'a.bmp', [[0]])
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            evaluate(self.pred, self.gt, self.root / 'report', 2)

    def test_rgb_rejected_and_palette_ids_preserved(self):
        path = self.gt / 'color.png'
        Image.new('RGB', (2, 2)).save(path)
        with self.assertRaisesRegex(ValueError, 'class IDs'):
            read_mask(path)
        palette = Image.new('P', (2, 1))
        palette.putpalette([value for i in range(256) for value in (i, i, i)])
        palette.putdata([1, 8])
        palette.save(path)
        np.testing.assert_array_equal(read_mask(path), [[1, 8]])

    def test_failed_validation_leaves_no_output(self):
        self.save(self.gt, 'a.png', [[0]])
        self.save(self.pred, 'a.png', [[9]])
        out = self.root / 'report'
        with self.assertRaises(ValueError):
            evaluate(self.pred, self.gt, out, 2)
        self.assertFalse(out.exists())

    def test_existing_report_not_overwritten(self):
        out = self.root / 'report'
        out.mkdir()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            evaluate(self.pred, self.gt, out, 2)


if __name__ == '__main__':
    unittest.main()
