"""Measure incremental cold building cost and warm tile replay, without the game or network."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import blockworker
import buildings
import geodesy
import photo_pack
import revisit
import roads
import streetphotos


def fixture(root, edge):
    rng = np.random.default_rng(42)
    Image.fromarray(rng.integers(0, 256, (1024, 2048, 3), dtype=np.uint8)).save(root / "test.jpg")
    frame = geodesy.EnuFrame(59.9358, 30.358)
    items, cameras = [], []
    for y in range(10, 250, 24):
        for x in range(4, 248, 16):
            ring = np.array([[x, y], [x + 12, y], [x + 12, y + 13], [x, y + 13]], float)
            spec = buildings.plan(ring, dict(height=10, num_floors=3, roof_shape="flat"))
            items.append((spec, 0., 0.))
            if x % 48 == 4 and y % 72 == 10:
                lat, lon, _ = frame.enu_to_geodetic(x + 6, y - 5)
                cameras.append(dict(lat=float(lat), lon=float(lon), heading=180, height=2, file="test.jpg"))
    manifest = root / "cameras.json"
    manifest.write_text(json.dumps(cameras))
    photo_pack.build(manifest, root, 2048, edge)
    return frame, items


def benchmark(root, runs, edge):
    frame, items = fixture(root, edge)
    out = root / "session"
    out.mkdir()
    vfs = "/temp/beamngEarth/session"
    key = revisit.key("roads", *streetphotos.key(root))
    name = "roads_1_0_0.json"
    def build(on):
        bld, _ = buildings.road_tile(frame, 0, 0, None, None, items=items, out_dir=str(out) if on else None,
                                     vfs_dir=vfs)
        return roads.write_tile(str(out), vfs, 1, 0, 0, [], bld=bld)
    def replay(fn):
        return blockworker._revisit_tile("roads", key, 1, 0, 0, str(out), vfs, name, fn,
                                         lambda _: {}, lambda path, _: path)
    blockworker._s = SimpleNamespace(cache_dir=str(root))
    build(False)
    replay(lambda: build(True))
    atlas = json.loads((out / name).read_text())["streetPhoto"]
    texture = out / Path(atlas["texture"]).name
    size = texture.stat().st_size
    texture.unlink()
    replay(lambda: sys.exit("cache miss"))
    assert texture.stat().st_size == size
    print(f"{len(items)} buildings, {size} bytes of DDS, {runs} runs, files already in OS cache")
    methods = {"stock": lambda: build(False), "photo": lambda: build(True), "revisit": lambda: replay(None)}
    stats = {k: [] for k in methods}
    for _ in range(runs):
        for k, fn in methods.items():
            start = time.perf_counter()
            fn()
            stats[k].append(1000 * (time.perf_counter() - start))
    for k, times in stats.items():
        p50, p95 = np.percentile(times, (50, 95))
        print(f"{k:8s} median {p50:.2f} ms  p95 {p95:.2f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--edge", type=int, default=1024, choices=[512, 1024, 2048])
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        benchmark(Path(directory), args.runs, args.edge)
