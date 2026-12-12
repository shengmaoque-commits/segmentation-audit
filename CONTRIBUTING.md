# Contributing

Please open an issue describing a concrete input, expected result, actual result,
and the tool/Python/NumPy/Pillow versions. Synthetic masks are preferred when
they reproduce the problem; do not upload private datasets.

For a fix, add a hand-calculated example or regression test and run:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Keep each PR focused. Changes to absent-class treatment, ignored pixels, class
mapping, or aggregation must document the new convention and compatibility
impact. Do not silently change existing metric definitions.

For a new feature, discuss the interface and verification strategy first.
The project currently targets hard-label semantic segmentation rather than
model training or inference. AI-assisted contributions are welcome when the
author can explain the change and verify its behavior.
