"""Create a deterministic report, keeping only numeric outputs."""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from segmentation_audit.cli import evaluate


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'demo-report')
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for folder in ('gt', 'pred'):
            (root / folder).mkdir()
            Image.fromarray(np.ones((2, 2), dtype=np.uint8)).save(root / folder / 'a.png')
        Image.fromarray(np.ones((1, 1), dtype=np.uint8)).save(root / 'gt/b.png')
        Image.fromarray(np.zeros((1, 1), dtype=np.uint8)).save(root / 'pred/b.png')
        result = evaluate(root / 'pred', root / 'gt', out, 2)
    assert abs(result['miou'] - 0.4) < 1e-12
    assert abs(result['foreground_miou'] - 0.8) < 1e-12
    print(f"Wrote {out}: mIoU=0.4, foreground mIoU=0.8, PA=0.8; temporary masks removed")


if __name__ == '__main__':
    main()
