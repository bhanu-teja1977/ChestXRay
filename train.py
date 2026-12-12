"""Root CLI wrapper forwarding to `backend/ml/train.py`."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from ml.train import main  # noqa: E402

if __name__ == "__main__":
    main()
