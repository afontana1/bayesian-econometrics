from __future__ import annotations

import sys
from pathlib import Path


def add_python_root_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    python_root = repo_root / "python"
    python_root_str = str(python_root)
    if python_root_str not in sys.path:
        sys.path.insert(0, python_root_str)
