"""Convert a local photo to PPM, or make two exact overlapping crops for testing.

Optional dependency: Pillow. No files are downloaded or overwritten.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--width", type=int, help="crop width; omit to convert the entire image")
    parser.add_argument("--height", type=int, help="crop height")
    parser.add_argument("--dx", type=int, default=0)
    parser.add_argument("--dy", type=int, default=0)
    args = parser.parse_args()
    from PIL import Image, ImageOps
    # EXIF orientation is applied before defining crop coordinates.
    with Image.open(args.photo) as raw:
        photo = ImageOps.exif_transpose(raw).convert("RGB")
    crop_mode = args.width is not None or args.height is not None
    if crop_mode:
        if args.width is None or args.height is None or min(args.width, args.height) < 1:
            parser.error("--width and --height must both be positive")
        if abs(args.dx) >= args.width or abs(args.dy) >= args.height:
            parser.error("crops must overlap")
        if args.width + abs(args.dx) > photo.width or args.height + abs(args.dy) > photo.height:
            parser.error("source is too small for the requested crops and displacement")
    elif args.dx or args.dy:
        parser.error("--dx/--dy require --width and --height")
    if args.output.exists():
        parser.error("output directory already exists; choose a new one")
    args.output.mkdir(parents=True)
    metadata = {"source": str(args.photo.resolve()), "source_size": list(photo.size), "exif_orientation_applied": True}
    if crop_mode:
        ax, ay = max(0, -args.dx), max(0, -args.dy)
        bx, by = ax + args.dx, ay + args.dy
        photo.crop((ax, ay, ax + args.width, ay + args.height)).save(args.output / "a.ppm")
        photo.crop((bx, by, bx + args.width, by + args.height)).save(args.output / "b.ppm")
        metadata.update(width=args.width, height=args.height, dx=args.dx, dy=args.dy)
    else:
        photo.save(args.output / "image.ppm")
    (args.output / "truth.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
