"""Live webcam HUD. Same as `resq live`; kept so `python app_live.py ...` still works.

Examples:
    python app_live.py
    python app_live.py --source 1 --conf 0.35 --sector Sector-Bravo-2
    python app_live.py --source footage.mp4 --record out.mp4 --tiled
    python app_live.py --source rtsp://camera.local/stream
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from resq_sense.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["live", *sys.argv[1:]]))
