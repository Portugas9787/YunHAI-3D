"""Launch global route-network navigation (default video: route_sample1)."""
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
    from server import main

    main(open_window=True)
