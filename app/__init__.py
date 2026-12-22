"""Miranda's desktop viewer."""

import os
from pathlib import Path

BUILD = Path(os.environ.get("MIRANDA_BUILD_DIR") or Path(__file__).resolve().parents[1]/"build").resolve()
