"""Directory evaluator. No prediction masks are generated or changed."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .metrics import confusion_matrix, normalize_ignore_indices, summarize, validate_class_names

SUFFIXES = {".png", ".tif", ".tiff", ".bmp"}


def discover(root):
    found = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            key = path.relative_to(root).with_suffix("").as_posix()
            if key in found:
                raise ValueError(f"Ambiguous mask key {key!r} (multiple extensions)")
            found[key] = path
    if not found:
        raise ValueError(f"No label masks found in {root}")
    return found


def read_mask(path, content=None):
    with Image.open(BytesIO(path.read_bytes() if content is None else content)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Multi-frame masks are unsupported: {path}")
        data = np.array(image)
    if data.ndim != 2:
        raise ValueError(f"Expected class IDs, not an RGB color visualization: {path}")
    # Pillow decodes 1-bit (mode "1") masks as bool; their label IDs are 0/1.
    if data.dtype == np.bool_:
        data = data.astype(np.uint8)
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(pred_root, gt_root, output, num_classes, ignore_indices=(255,), background=0, absent="exclude", class_names=None):
    validate_class_names(class_names, num_classes)
    ignore_indices = normalize_ignore_indices(ignore_indices)
    pred_root, gt_root, output = map(lambda p: Path(p).resolve(), (pred_root, gt_root, output))
    if output.exists():
        raise ValueError("Output already exists; choose a new directory")
    predictions, targets = discover(pred_root), discover(gt_root)
    if predictions.keys() != targets.keys():
        missing = sorted(targets.keys() - predictions.keys())
        extra = sorted(predictions.keys() - targets.keys())
        raise ValueError(f"Mask pairing mismatch: missing={missing[:10]}, extra={extra[:10]}")
    total = np.zeros((num_classes, num_classes), dtype=np.int64)
    rows, manifest = [], []
    for key in sorted(targets):
        gt, pred = targets[key], predictions[key]
        gt_bytes, pred_bytes = gt.read_bytes(), pred.read_bytes()
        try:
            cm = confusion_matrix(read_mask(gt, gt_bytes), read_mask(pred, pred_bytes), num_classes, ignore_indices)
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
        total += cm
        rows.append({"image": key, **summarize(cm, background, absent)})
        manifest.append({"image": key, "target": gt.relative_to(gt_root).as_posix(),
                         "prediction": pred.relative_to(pred_root).as_posix(),
                         "target_sha256": hashlib.sha256(gt_bytes).hexdigest(),
                         "prediction_sha256": hashlib.sha256(pred_bytes).hexdigest()})
    aggregate = {"num_images": len(rows), **summarize(total, background, absent)}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".segmentation-audit-", dir=output.parent))
    try:
        write_json(temporary / "summary.json", aggregate)
        write_json(temporary / "protocol.json", {
            "version": __version__, "num_classes": num_classes, "background": background,
            "class_names": class_names,
            "ignore_indices": list(ignore_indices), "absent_class_mean": absent,
            "matrix_axes": "rows=ground_truth, columns=prediction",
            "pairing": "recursive relative path without extension; exact key sets required",
            "undefined_class_iou": "null when union is zero, even when absent=zero",
            "empty_pixel_accuracy": "null", "units": "fractions, not percentages",
            "aggregate": "metrics from the summed confusion matrix, not mean per-image mIoU",
            "ignore_rule": "ignore by ground truth only; validate predictions on remaining pixels",
        })
        write_json(temporary / "manifest.json", manifest)
        with (temporary / "per_image.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        with (temporary / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
            columns = ["image", "valid_pixels", "miou", "foreground_miou", "pixel_accuracy"]
            columns += [f"iou_{i}" for i in range(num_classes)]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                values = {key: row[key] for key in columns[:5]}
                values.update({f"iou_{i}": value for i, value in enumerate(row["class_iou"])})
                writer.writerow(values)
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return aggregate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--background", type=int, default=0)
    parser.add_argument("--class-names", type=Path, help="UTF-8 JSON array of names ordered by class ID")
    ignore = parser.add_mutually_exclusive_group()
    ignore.add_argument("--ignore-index", type=int, action="append", help="Repeatable; default: 255")
    ignore.add_argument("--no-ignore", action="store_true", help="Evaluate every ground-truth pixel")
    parser.add_argument("--absent", choices=["exclude", "zero"], default="exclude")
    args = parser.parse_args(argv)
    if args.num_classes < 1:
        parser.error("--num-classes must be positive")
    try:
        class_names = json.loads(args.class_names.read_text(encoding="utf-8-sig")) if args.class_names else None
        result = evaluate(args.pred, args.gt, args.out, args.num_classes,
                          () if args.no_ignore else ((255,) if args.ignore_index is None else tuple(args.ignore_index)),
                          args.background, args.absent, class_names)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
