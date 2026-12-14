import sys
from pathlib import Path

# Allow running the tests with either ``pytest`` or ``python -m pytest`` from
# the repository root without installing the project.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
