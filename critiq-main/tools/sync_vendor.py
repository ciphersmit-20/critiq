"""Copy ``critiq-colab/critiq_models`` into ``critiq/inference/_vendor/critiq_models``.

Run after changing any model code in critiq-colab::

    python tools/sync_vendor.py

``tests/test_contract.py`` fails if the two copies ever differ.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]
SRC = MAIN.parent / "critiq-colab" / "critiq_models"
DST = MAIN / "critiq" / "inference" / "_vendor" / "critiq_models"
FILES = ("__init__.py", "architectures.py", "feature_spec.py", "io.py", "runtime.py")


def main() -> int:
    if not SRC.is_dir():
        print(f"source not found: {SRC}", file=sys.stderr)
        return 1
    DST.mkdir(parents=True, exist_ok=True)
    (DST.parent / "__init__.py").write_text('"""Vendored copies of external project code."""\n', encoding="utf-8")
    for name in FILES:
        shutil.copyfile(SRC / name, DST / name)
        print(f"copied {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
