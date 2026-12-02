"""Launch the fixed-route navigation window for a video number or file."""
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
    from server import main

    main(open_window=True)
