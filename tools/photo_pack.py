"""Pack level street panoramas for the live road workers. See docs/STREET_PHOTOS.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageFilter

sys.path.append(str(Path(__file__).resolve().parents[1] / "server"))
import streetphotos as photos


def facade_axis(rgb):
    """Dominant direction of horizontal architecture in a level panorama, modulo 90 degrees.

    A horizontal line on a vertical wall has tan(elevation) = k cos(azimuth - normal).
    The image gradient therefore votes for the wall normal. Exclude the horizon and sky.
    """
    gray = rgb.convert("L").resize((2048, 1024)).filter(ImageFilter.GaussianBlur(1.3))
    gy, gx = np.gradient(np.asarray(gray, float))
    y, x = np.nonzero((abs(gy) > 7) & (abs(gx) < abs(gy) * 1.6))
    elevation = np.pi * (.5 - (y + .5) / 1024)
    azimuth = np.pi * ((x + .5) / 1024 - 1)
    normal = azimuth - np.arctan2(-gx[y, x] / gy[y, x], np.sin(elevation) * np.cos(elevation))
    sel = (elevation > .15) & (elevation < 1.38)
    votes, _ = np.histogram(np.degrees(normal[sel]) % 90, 90, (0, 90), weights=abs(gy[y, x][sel]))
    smooth = sum(np.roll(votes, k) for k in range(-3, 4))
    if sel.sum() < 1500 or smooth.max() < 2 * smooth.mean():
        return -1
    return float(np.argmax(smooth)) + .5


def build(manifest, root, width=4096, edge=1024, sharpen=False):
    if width not in (1024, 2048, 4096, 8192) or edge not in (512, 1024, 2048):
        raise ValueError("Invalid source or atlas resolution")
    sources = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(sources, list) or not 1 <= len(sources) <= 1000000:
        raise ValueError("Expected a non-empty list of panorama records")
    records = []
    for entry in sources:
        lat, lon, height, heading = (float(entry[k]) for k in ("lat", "lon", "height", "heading"))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180 and .3 <= height <= 12 and np.isfinite(heading)):
            raise ValueError(f"Invalid pose for {entry['file']}")
        records.append(((lat, lon, height, heading % 360, bool(entry.get("align")), bool(entry.get("keep_base"))), manifest.parent / entry["file"]))
    records.sort()
    root.mkdir(exist_ok=True, parents=True)
    target = root / photos.PACK
    digest = hashlib.sha256()
    temp = tempfile.NamedTemporaryFile(dir=root, delete=False)
    try:
        with temp:
            temp.write(bytes(photos.HEADER.size))
            index = np.array([pose for pose, _ in records], dtype=photos.INDEX)
            temp.write(bytes(index.nbytes))
            for i, (pose, path) in enumerate(records):
                with Image.open(path) as src:
                    if src.width != 2 * src.height:
                        raise ValueError(f"{path}: expected a level 2:1 panorama")
                    rgb = src.convert("RGB").resize((width, width // 2), Image.Resampling.LANCZOS)
                    index["axis"][i] = facade_axis(rgb) if pose[-2] else -1
                    if sharpen:
                        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1, percent=45, threshold=4))
                    raw = rgb.convert("RGBA").tobytes()
                    temp.write(raw)
                    digest.update(raw)
            digest.update(index.tobytes())
            temp.seek(0)
            temp.write(photos.HEADER.pack(photos.MAGIC, len(records), width, edge, digest.digest()))
            temp.write(index.tobytes())
        os.replace(temp.name, target)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path, help="Game user folder's temp/beamngEarth directory")
    parser.add_argument("--width", type=int, default=4096, choices=[1024, 2048, 4096, 8192])
    parser.add_argument("--edge", type=int, default=1024, choices=[512, 1024, 2048])
    parser.add_argument("--sharpen", action="store_true")
    print(build(**vars(parser.parse_args())))
