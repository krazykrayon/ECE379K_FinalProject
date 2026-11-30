"""Download public OpenCV stitching samples and record their source and hashes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request


folder = Path("data")
folder.mkdir(exist_ok=True)
records = []
for number in range(1, 4):
    name = f"boat{number}.jpg"
    path = folder / name
    url = f"https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/{name}"
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            contents = response.read(32 * 1024 * 1024 + 1)
        if len(contents) > 32 * 1024 * 1024:
            raise ValueError("Sample exceeds 32 MiB")
        with path.open("xb") as output:
            output.write(contents)
    records.append({"file": name, "url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    print(path)
(folder / "sources.json").write_text(json.dumps({"checked_utc": datetime.now(timezone.utc).isoformat(),
    "source": "OpenCV opencv_extra/testdata/stitching; retain upstream image notices",
    "images": records}, indent=2) + "\n")
