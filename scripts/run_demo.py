#!/usr/bin/env python3
"""End-to-end simulation demo of the CD-PSIICOS connectivity pipeline.

Generates realistic multi-subject sensor-space MEG epochs on ``fsaverage`` (ico2),
runs the full CD-PSIICOS network and rank-sweep analysis using ``dkleeva/CD-PSIICOS``,
and saves both publication-style figures along with intermediate arrays and JSON stats.

Usage:
    python scripts/run_demo.py --out-dir outputs/demo
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desync_connect.cli import run_demo_cli

if __name__ == "__main__":
    run_demo_cli()
