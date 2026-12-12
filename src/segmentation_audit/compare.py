"""Compare saved reports without requiring prediction masks."""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

from .cli import write_json
from .metrics import summarize

import numpy as np

FIELDS = ('miou', 'foreground_miou', 'pixel_accuracy')
PROTOCOL_KEYS = ('num_classes', 'background', 'ignore_indices', 'absent_class_mean', 'ignore_rule')


def load_report(root):
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    rows = {}
    for line in (root / 'per_image.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        key = row['image']
        if key in rows:
            raise ValueError(f'Duplicate image in report: {key}')
        matrix = np.asarray(row['confusion_matrix'])
        if matrix.shape != (protocol['num_classes'], protocol['num_classes']):
            raise ValueError(f'Confusion matrix shape mismatch: {key}')
        derived = summarize(matrix, protocol['background'], protocol['absent_class_mean'])
        if any(row[name] != derived[name] for name in derived):
            raise ValueError(f'Inconsistent per-image metrics: {key}')
        rows[key] = row
    if not rows:
        raise ValueError('Report contains no images')
    total = sum(np.asarray(row['confusion_matrix']) for row in rows.values())
    derived = summarize(total, protocol['background'], protocol['absent_class_mean'])
    if summary['num_images'] != len(rows) or any(summary[name] != derived[name] for name in derived):
        raise ValueError('Summary does not match pooled per-image counts')
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    targets = {item['image']: item['target_sha256'] for item in manifest}
    if len(manifest) != len(targets) or targets.keys() != rows.keys():
        raise ValueError('Manifest image keys do not match metrics')
    return protocol, summary, rows, targets


def compare(baseline, candidate, output):
    baseline, candidate, output = map(Path, (baseline, candidate, output))
    if output.exists():
        raise ValueError('Output already exists; choose a new directory')
    bp, bs, br, bt = load_report(baseline)
    cp, cs, cr, ct = load_report(candidate)
    if any(bp[key] != cp[key] for key in PROTOCOL_KEYS):
        raise ValueError('Evaluation protocols differ')
    if br.keys() != cr.keys() or bt != ct:
        raise ValueError('Reports must cover identical image keys and ground-truth hashes')

    def delta(left, right):
        return None if left is None or right is None else right - left

    rows = []
    for key in sorted(br):
        if br[key]['valid_pixels'] != cr[key]['valid_pixels']:
            raise ValueError(f'Valid pixel count differs: {key}')
        row = {'image': key, 'valid_pixels': br[key]['valid_pixels']}
        for name in FIELDS:
            row.update({f'baseline_{name}': br[key][name], f'candidate_{name}': cr[key][name],
                        f'delta_{name}': delta(br[key][name], cr[key][name])})
        rows.append(row)
    result = {'num_images': len(rows), 'delta_direction': 'candidate minus baseline',
              'units': 'fractions, not percentage points',
              'dataset_delta': {name: delta(bs[name], cs[name]) for name in FIELDS},
              'baseline': bs, 'candidate': cs,
              'baseline_version': bp['version'], 'candidate_version': cp['version']}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.segmentation-compare-', dir=output.parent))
    try:
        write_json(temporary / 'comparison.json', result)
        with (temporary / 'per_image_delta.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(args.baseline, args.candidate, args.out)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'error: {error}\n')
    print(json.dumps(result['dataset_delta'], allow_nan=False))


if __name__ == '__main__':
    main()
