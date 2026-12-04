"""Launcher for hotroad.infer that works with `python -I` (which ignores the current directory)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import main  # noqa: E402

if __name__ == "__main__":
    main()
