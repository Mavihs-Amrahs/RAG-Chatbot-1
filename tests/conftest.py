from pathlib import Path
import sys

# Ensure imports resolve from the repository root when pytest collects tests.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
