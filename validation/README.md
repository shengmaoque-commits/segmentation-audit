# Independent metric verification

The [2026-12-12 results](sklearn-2026-12-12.json) preserve all **120 passing
synthetic comparison cases**, including actual and reference numerical metrics,
confusion matrices, seeds, conventions and dependency versions. The
[source receipt](sklearn-2026-12-12-source.json) links the exact tested commit and
successful Actions run and records the downloaded artifact and JSON checksums.
These files remain available after the temporary Actions artifact expires.

The reference uses scikit-learn 1.6.1. Zero-union class IoUs are normalized to
`null` for comparison with this tool; macro Jaccard selects the appropriate
classes for the configured absent-class and background rules. Empty valid
pixel sets are handled explicitly because their metrics are undefined (or
zero means under the configured `absent=zero` rule).

Run `python examples/verify_sklearn.py --out new-results.json` after installing
the package and scikit-learn 1.6.1. The output path must not already exist.

This is a correctness check on synthetic labels, not a model benchmark or a
claim about real-dataset accuracy. The source commit in the receipt identifies
what was tested; later documentation commits do not change that provenance.
