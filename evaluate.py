#!/usr/bin/env python3
"""Run the public RSPrune evaluation interface from a source checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rsprune.cli import get_args, main


if __name__ == "__main__":
    main()
