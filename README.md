# segmentation-audit

[中文说明](README.zh-CN.md)

[![Tests](https://github.com/shengmaoque-commits/segmentation-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/shengmaoque-commits/segmentation-audit/actions/workflows/tests.yml)

Keep the numbers you need to explain a semantic segmentation evaluation:
per-image confusion matrices and metrics, a pooled dataset summary, and the
protocol that produced them. Runs on CPU with NumPy and Pillow. No model,
training framework, or GPU required.

Useful for checking segmentation downstream of infrared/visible image fusion,
super-resolution pipelines, or any model that exports integer label masks.

## Quick start

Install from the repository (not published on PyPI):

```bash
git clone https://github.com/shengmaoque-commits/segmentation-audit.git
cd segmentation-audit
python -m pip install .
python examples/synthetic_demo.py demo-report
```

The synthetic example produces **mIoU 0.4, foreground mIoU 0.8, PA 0.8**.
Its temporary masks are removed automatically. The numerical report remains.

Evaluate your own masks:

```bash
segmentation-audit --pred predictions --gt ground_truth --num-classes 9 --out reports/run-001
```

For nine classes, `miou` is the configured nine-class mean (mIoU9), subject to
the absent-class rule below. `foreground_miou` excludes background class 0 by
default. All values are fractions, not percentages.

## Output files

| File | Contents |
| --- | --- |
| `per_image.jsonl` | Each image's full confusion matrix, class unions, class IoUs, mIoU, foreground mIoU, pixel accuracy, and valid pixel count |
| `per_image.csv` | Scalar metrics and one IoU column per class; undefined values are empty cells |
| `summary.json` | Dataset metrics calculated from the **sum of all confusion matrices** |
| `protocol.json` | Class count, background, ignore labels, absent-class convention, pairing and aggregation rules, tool version |
| `manifest.json` | Relative input filenames and SHA-256 hashes of the exact bytes decoded for evaluation |

The hashes record provenance; they do **not** replace per-image metrics or
make deleted masks recoverable. The tool never deletes or modifies input
masks. It creates no prediction images or visualization previews.

## Compare two saved reports

```bash
segmentation-audit-compare --baseline reports/baseline --candidate reports/new-model --out comparisons/new-vs-baseline
```

This uses only the saved reports; prediction masks need not still exist. It
checks per-image metrics against their confusion matrices, checks each dataset
summary against pooled counts, and requires matching protocols, image keys,
ground-truth hashes, and valid pixel counts for each ground-truth class in each
image. Ignore labels are compared as sets, including in older reports with
repeated labels or a different order. This is a consistency check, not
proof against deliberately modified reports or proof that inputs were aligned.

`per_image_delta.csv` contains baseline, candidate and difference columns for
mIoU, foreground mIoU and PA. `comparison.json` contains dataset-level differences
computed from the pooled summaries, not averaged per-image differences. Deltas
are candidate minus baseline, in fractional units. Undefined comparisons stay
`null` in JSON and empty in CSV; they are not treated as zero improvements.

`per_class_delta.csv` gives pooled TP, FP, FN and IoU for each class in both
reports, plus the IoU difference. Per-image CSV also includes `delta_iou_ID`.

### Class names

Optionally pass `--class-names classes.json` to the evaluation command. The file
is a UTF-8 JSON array with one unique nonempty name per class ID, in ID order;
for a two-class dataset, for example: `["background", "foreground"]`.
Names are saved in the protocol and used in class comparisons. If both reports
have names, their order must match. Older reports without names remain supported;
when only one side has names, those names are display labels, and
`class_names_available` records the missing metadata. This does not verify that
the unnamed report used the same class semantics.

## Input contract

* Masks must store integer class IDs, from 0 through `num_classes - 1`.
  One-bit binary masks are supported and decoded as class IDs 0 and 1.
* Supported files: PNG, TIFF, and BMP. Multi-frame files are rejected.
* Palette PNGs preserve their class indices. RGB color visualizations are
  rejected; they must be explicitly mapped to class IDs upstream.
* Files pair by recursive relative path without extension: `scene/a.png`
  pairs with `scene/a.tif`. Missing pairs, extra predictions and duplicate
  keys are errors. Files are never paired by directory-list order.
* Prediction and target dimensions must match. No silent resize or crop.
* Only ground-truth ignore labels remove pixels. An invalid prediction on a
  valid target pixel is an error, not an ignored pixel.
  Python callers using a one-shot iterator for `evaluate(..., ignore_indices=...)`
  before v0.3.1 should check those reports: later images could include ignored
  pixels and the saved ignore list could be empty. The CLI passed a tuple.
* Use a new output directory for every run. Existing reports are not overwritten.
  Input validation completes before report creation, and outputs are staged
  before the report directory is published.

## Metric conventions

Confusion matrix rows are ground truth; columns are predictions. For class
`c`, `IoU = TP / (target_count + prediction_count - TP)`. Pixel accuracy is
the total diagonal divided by the total valid pixel count.

Classes with zero union have an undefined IoU, represented as JSON `null`.
With the default `--absent exclude`, undefined classes are excluded from each
mean; if no classes qualify, the mean is `null`. With `--absent zero`, those
classes contribute zero to the mean, but their individual IoU remains `null`.
Pixel accuracy is `null` when there are no valid pixels. A background-only
image therefore has undefined foreground mIoU under `exclude`.

Foreground mIoU excludes the background **class from the mean**, not background
pixels from the confusion matrix. Foreground false positives on background
pixels still count. The same conventions apply to per-image and pooled metrics.

Dataset mIoU is **not** the mean of image-level mIoUs. In the synthetic example,
the image-level mean is 0.5, while the pooled result is 0.4.

Options:

```bash
# Include absent classes as zeros when calculating means.
segmentation-audit --pred pred --gt gt --num-classes 9 --absent zero --out report-zero

# Choose a background label and multiple ground-truth ignore labels.
segmentation-audit --pred pred --gt gt --num-classes 9 --background 0 --ignore-index 255 --ignore-index 254 --out report-custom

# No ignored labels (for example, if 255 is a legitimate class ID).
segmentation-audit --pred pred --gt gt --num-classes 256 --no-ignore --out report-256
```

## Development and scope

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Tests include hand-calculated matrices, empty/ignored images, pooled versus
image-averaged results, input pairing, palette IDs, and invalid inputs. CI runs
on Windows and Linux with Python 3.9 and 3.12.

An additional CI job cross-checks confusion matrices, per-class and mean IoU,
foreground mIoU, and PA against scikit-learn on synthetic masks (1, 2 and 9
classes, fixed seeds, absent classes, ignored pixels, and alternate background
IDs). It uploads every case's numerical results and dependency versions as the
`sklearn-reference-results` Actions artifact. This checks metric calculations;
it is not a real-dataset model benchmark. To reproduce:

```sh
python -m pip install scikit-learn==1.6.1
python examples/verify_sklearn.py --out reference-results/sklearn.json
```

scikit-learn is only needed for this verification, not normal evaluation.
The first [120-case numerical verification record](validation/README.md) is
also committed with source provenance, so it survives artifact expiration.

This initial release evaluates hard-label semantic segmentation only: no
instance segmentation, detection AP, probabilistic calibration, class remapping,
or model inference. Input masks must already be spatially aligned. Reports
contain relative filenames, so review them before sharing private dataset names.

Contributions with a minimal reproduction, explicit metric convention, and a
regression test are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
