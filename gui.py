from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bakalaurinis_app.gui import launch_gui


if __name__ == "__main__":
    launch_gui()
