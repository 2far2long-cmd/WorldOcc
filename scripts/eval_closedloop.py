"""Run a single clip-map evaluation cell or combine disjoint shards."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worldocc.eval.closedloop.runner import run


if __name__ == '__main__':
    run()
