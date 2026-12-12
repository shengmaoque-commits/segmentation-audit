"""Rows are ground truth and columns are predictions. Metrics are fractions."""
from operator import index

import numpy as np


def normalize_ignore_indices(indices):
    """Consume an iterable once and give equivalent ignore rules the same representation."""
    try:
        return tuple(sorted({index(label) for label in indices}))
    except TypeError as error:
        raise ValueError("ignore_indices must be an iterable of integer label IDs") from error


def validate_class_names(class_names, num_classes):
    if class_names is not None:
        if (not isinstance(class_names, list) or len(class_names) != num_classes
                or any(not isinstance(name, str) or not name.strip() for name in class_names)
                or len(set(class_names)) != len(class_names)):
            raise ValueError("class_names must be a list of unique nonempty strings, one per class ID")


def confusion_matrix(target, prediction, num_classes, ignore_indices=(255,)):
    if not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    target, prediction = np.asarray(target), np.asarray(prediction)
    if target.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("Target and prediction must have identical 2-D shapes; no automatic resizing")
    if not all(np.issubdtype(x.dtype, np.integer) for x in (target, prediction)):
        raise ValueError("Masks must contain integer class IDs")
    valid = ~np.isin(target, tuple(ignore_indices))
    gt, pred = target[valid], prediction[valid]
    if np.any((gt < 0) | (gt >= num_classes)):
        raise ValueError("Ground-truth class ID outside configured range")
    if np.any((pred < 0) | (pred >= num_classes)):
        raise ValueError("Prediction class ID outside configured range on a valid target pixel")
    encoded = gt.astype(np.int64) * num_classes + pred.astype(np.int64)
    return np.bincount(encoded, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def summarize(matrix, background=0, absent="exclude"):
    cm = np.asarray(matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
        raise ValueError("Confusion matrix must be nonempty and square")
    if not np.issubdtype(cm.dtype, np.integer) or np.any(cm < 0):
        raise ValueError("Confusion matrix must contain nonnegative integer counts")
    if absent not in ("exclude", "zero"):
        raise ValueError("absent must be exclude or zero")
    if background is not None and not 0 <= background < len(cm):
        raise ValueError("background must be a valid class ID or None")
    true_positive = np.diag(cm)
    union = cm.sum(axis=0) + cm.sum(axis=1) - true_positive
    iou = [float(tp / total) if total else None for tp, total in zip(true_positive, union)]

    def mean(indices):
        values = [iou[i] if iou[i] is not None else 0.0
                  for i in indices if iou[i] is not None or absent == "zero"]
        return float(np.mean(values)) if values else None

    valid_pixels = int(cm.sum())
    return {
        "confusion_matrix": cm.tolist(),
        "class_iou": iou,
        "class_union": union.tolist(),
        "miou": mean(range(len(cm))),
        "foreground_miou": mean(i for i in range(len(cm)) if i != background),
        "pixel_accuracy": float(true_positive.sum() / valid_pixels) if valid_pixels else None,
        "valid_pixels": valid_pixels,
    }
