"""Make the independent package and the enclosing optimizer available to pytest."""

import sys
from pathlib import Path

folder = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(folder.parent), str(folder)]
