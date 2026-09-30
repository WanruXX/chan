"""
Chan - A PyTorch-based quantitative analysis framework for stock and economy data.
"""

import sys
from pathlib import Path

_jiushu_path = Path(__file__).resolve().parent.parent / "jiushu"
if _jiushu_path.is_dir() and str(_jiushu_path) not in sys.path:
	sys.path.append(str(_jiushu_path))

__version__ = "0.1.0"

__all__ = ["__version__"]
