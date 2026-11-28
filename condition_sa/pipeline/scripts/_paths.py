"""Put `condition/src` on sys.path so the scripts import the package in place.

Mirrors DegreeofRecovery/paper_release/scripts/_paths.py: no install step is
needed to run the pipeline from a checkout.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from condition.paths import *  # noqa: E402,F401,F403
