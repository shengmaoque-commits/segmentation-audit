"""Independent synthetic cross-check; scikit-learn is a verification-only dependency."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix as reference_matrix, jaccard_score

from segmentation_audit import __version__
from segmentation_audit.metrics import confusion_matrix, summarize


def verify():
    cases = []
    for seed in (0, 17, 2026):
        rng = np.random.default_rng(seed)
        for count in (1, 2, 9):
            for scenario in ('random', 'absent', 'background_only', 'all_ignored'):
                target = rng.integers(0, count, size=(13, 19))
                prediction = rng.integers(0, count, size=target.shape)
                if scenario == 'absent':
                    target %= max(1, count - 1)
                    prediction %= max(1, count - 1)
                elif scenario == 'background_only':
                    target.fill(0)
                    prediction.fill(0)
                if scenario == 'all_ignored':
                    target.fill(255)
                else:
                    target[rng.random(target.shape) < 0.2] = 255
                # Out-of-range predictions at ignored pixels must not affect results.
                prediction[target == 255] = 999
                valid = target != 255
                gt, pred = target[valid], prediction[valid]
                labels = list(range(count))
                expected_cm = (reference_matrix(gt, pred, labels=labels) if gt.size
                               else np.zeros((count, count), dtype=np.int64))
                actual_cm = confusion_matrix(target, prediction, count)
                np.testing.assert_array_equal(actual_cm, expected_cm)
                union = expected_cm.sum(0) + expected_cm.sum(1) - expected_cm.diagonal()
                raw_iou = (jaccard_score(gt, pred, labels=labels, average=None, zero_division=0)
                           if gt.size else np.zeros(count))
                expected_iou = [float(value) if union[i] else None
                                for i, value in enumerate(raw_iou)]
                for absent in ('exclude', 'zero'):
                    for background in sorted({0, count - 1}):
                        actual = summarize(actual_cm, background=background, absent=absent)
                        expected = {'class_iou': expected_iou,
                                    'pixel_accuracy': float(accuracy_score(gt, pred)) if gt.size else None}
                        for name, available in [('miou', labels),
                                                ('foreground_miou', [i for i in labels if i != background])]:
                            selected = [i for i in available if absent == 'zero' or union[i]]
                            expected[name] = (float(jaccard_score(gt, pred, labels=selected,
                                                                average='macro', zero_division=0))
                                              if gt.size and selected else
                                              (0.0 if selected else None))
                        for name, value in expected.items():
                            if isinstance(value, list):
                                for left, right in zip(actual[name], value):
                                    if right is None:
                                        assert left is None, (seed, count, scenario, name)
                                    else:
                                        np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)
                            elif value is None:
                                assert actual[name] is None, (seed, count, scenario, name)
                            else:
                                np.testing.assert_allclose(actual[name], value, rtol=0, atol=1e-12)
                        cases.append({'seed': seed, 'num_classes': count, 'scenario': scenario,
                                      'absent': absent, 'background': background,
                                      'actual': actual, 'reference': expected,
                                      'reference_confusion_matrix': expected_cm.tolist()})
    return {'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                         'scikit_learn': sklearn.__version__, 'segmentation_audit': __version__},
            'protocol': {'data': 'synthetic integer masks, 13x19', 'ignore_index': 255,
                         'absolute_tolerance': 1e-12, 'relative_tolerance': 0,
                         'absent_iou': 'null for zero union; sklearn zero_division=0 normalized by union',
                         'scope': 'metric correctness, not real-dataset model quality'},
            'num_cases': len(cases), 'all_passed': True, 'cases': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output already exists; choose a new file')
    result = verify()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Passed {result['num_cases']} independent reference comparisons: {args.out}")


if __name__ == '__main__':
    main()
