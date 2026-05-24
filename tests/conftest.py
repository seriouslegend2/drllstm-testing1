"""Pytest fixtures shared across the test suite."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when running `pytest` from anywhere.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
