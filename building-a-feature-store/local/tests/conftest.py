import sys
import warnings
from pathlib import Path

LOCAL_DIR = Path(__file__).resolve().parents[1]
for p in (LOCAL_DIR, LOCAL_DIR / "feature_repo"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
