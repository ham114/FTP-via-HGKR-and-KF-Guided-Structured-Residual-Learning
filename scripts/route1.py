"""Run in the existing aviation-tsfm Anaconda environment; no new dependencies."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from aviation_tsfm.route1.cli import main

if __name__ == '__main__':
    main()
