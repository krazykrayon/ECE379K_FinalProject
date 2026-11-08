"""Fetch a small OpenCV photo sample set and convert it to PPM for local tests.

Requires Pillow. Photos stay in ignored data/; upstream URLs and SHA-256 are
recorded. This does not redistribute or assert ownership of upstream images.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, choices=range(2, 7), default=3)
    args = parser.parse_args()
    from PIL import Image
    if args.output.exists():
        parser.error("Choose a new output directory; existing files are protected")
    args.output.mkdir(parents=True)
    records = []
    try:
        for index in range(1, args.count + 1):
            name = f"boat{index}.jpg"
            url = f"https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "ECE379K-stitcher-test-data"})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read(32 * 1024 * 1024 + 1)
            if len(data) > 32 * 1024 * 1024:
                raise ValueError("Sample exceeds 32 MiB download limit")
            path = args.output / name
            with path.open("xb") as stream:
                stream.write(data)
            with Image.open(path) as raw:
                rgb = raw.convert("RGB")
                rgb.save(path.with_suffix(".ppm"))
                size = list(rgb.size)
            records.append({"file": name, "url": url, "sha256": hashlib.sha256(data).hexdigest(), "size": size})
            print(f"Downloaded {name}: {size}", flush=True)
    finally:
        manifest = {"downloaded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "upstream": "https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching",
                    "notice": "External test data; consult upstream license and image-specific notices before redistribution",
                    "images": records}
        (args.output / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
