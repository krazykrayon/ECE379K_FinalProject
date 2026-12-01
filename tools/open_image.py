"""Open a saved overview using the desktop available on this machine."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


path = Path(sys.argv[1]).resolve()
if os.name == "nt":
    os.startfile(path)
elif "microsoft" in os.uname().release.lower() and shutil.which("powershell.exe"):
    windows_path = subprocess.check_output(["wslpath", "-w", str(path)], universal_newlines=True).strip()
    quoted = windows_path.replace("'", "''")
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", f"Start-Process -FilePath '{quoted}'"], check=True)
elif shutil.which("xdg-open") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    subprocess.run(["xdg-open", str(path)], check=True)
elif sys.platform == "darwin":
    subprocess.run(["open", str(path)], check=True)
else:
    print(path)
