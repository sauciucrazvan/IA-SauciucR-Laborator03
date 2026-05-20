import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from gui_application import AILabApp

if __name__ == "__main__":
    app = AILabApp()
    app.mainloop()
