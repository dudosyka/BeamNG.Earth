"""Bake local level 360 photos into a textured BeamNG.Earth local model. See docs/PHOTO_BUILDINGS.md."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

import cv2
import numpy as np


@lru_cache(maxsize=2)
def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape[:2]) >= 32767:
        raise ValueError(f"Invalid image or too large for remap: {path}")
    return image


def project(photo, camera, start, end, height, width_px, height_px):
    """Inverse projection. Panorama centre faces heading degrees clockwise from north."""
    h, w = photo.shape[:2]
    if w != 2 * h:
        raise ValueError("Expected a level 2:1 equirectangular panorama")
    x, y, z = camera["xyz"]
    u = (np.arange(width_px) + .5) / width_px
    east, north = start[:, None] + (end - start)[:, None] * u
    azimuth = np.arctan2(east - x, north - y) - np.radians(camera["heading"])
    col = ((azimuth / (2 * np.pi) + .5) % 1 * w - .5).astype("f")
    distance = np.hypot(east - x, north - y)
    result = np.empty((height_px, width_px, 3), np.uint8)
    for i in range(0, height_px, 128):
        block = result[i:i + 128]
        dz = height * (1 - (np.arange(i, i + len(block)) + .5) / height_px) - z
        row = (.5 - np.arctan2(dz[:, None], distance) / np.pi) * h - .5
        cv2.remap(photo, np.tile(col, (len(block), 1)), row.clip(1, h - 2).astype("f"),
                  cv2.INTER_CUBIC, dst=block, borderMode=cv2.BORDER_WRAP)
    return result


def choose_camera(cameras, start, end):
    # CCW outline, so the outside is on the right. Penalise oblique and distant views.
    dx, dy = end - start
    normal = np.array([dy, -dx]) / np.hypot(dx, dy)
    best, score = None, 0
    for camera in cameras:
        delta = np.array(camera["xyz"][:2]) - (start + end) / 2
        depth = delta @ normal
        if depth <= .1:
            continue
        quality = depth / (delta @ delta)
        if quality > score:
            best, score = camera, quality
    return best


def enhance(image, scale, limit):
    h, w = image.shape[:2]
    ratio = min(scale, limit / max(h, w))
    if ratio == 1:
        return image
    if ratio < 1:
        return cv2.resize(image, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)
    large = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_LANCZOS4)
    return cv2.addWeighted(large, 1.25, cv2.GaussianBlur(large, (0, 0), 1), -.25, 0)


def dimensions(width, height, ppm, limit):
    density = min(float(ppm), limit / max(width, height))
    if not density > 0:
        raise ValueError("Expected positive ppm")
    return max(2, round(width * density)), max(2, round(height * density))


def flat_photo(folder, source, width, height, limit):
    """Pre-rectified texture, or a perspective shot with the four wall/roof corners."""
    if isinstance(source, str):
        return read_image(folder / source)
    img = read_image(folder / source["file"])
    corners = np.asarray(source["corners"], np.float32)
    if (corners.shape != (4, 2) or not np.isfinite(corners).all() or np.any(corners < 0)
            or np.any(corners >= img.shape[1::-1]) or not cv2.isContourConvex(corners)
            or cv2.contourArea(corners, oriented=True) <= 0):
        raise ValueError("Expected four clockwise image corners from top left")
    # Retain the detail of the more finely sampled edge of the photo.
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    ppm = max(max(lengths[::2]) / width, max(lengths[1::2]) / height)
    w, h = dimensions(width, height, ppm, limit)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    transform = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, transform, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def faces(spec, folder):
    points = np.asarray(spec["outline"], float)
    height = float(spec["height"])
    if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 64
            or not np.isfinite(points).all() or not 0 < height <= 1000):
        raise ValueError("Expected 3..64 vertices and a positive height")
    bounds = np.ptp(points, axis=0)
    if max(bounds) > 1000:
        raise ValueError("Model exceeds BeamNG.Earth size limit")
    points -= points.min(0) + bounds / 2
    edges = list(zip(points, np.roll(points, -1, axis=0)))
    for i, (a, b) in enumerate(edges):
        dx, dy = b - a
        side = dx * (points[:, 1] - a[1]) - dy * (points[:, 0] - a[0])
        if np.any(np.delete(side, [i, (i + 1) % len(points)]) <= 0):
            raise ValueError("Outline must be strictly convex and counterclockwise")
    limit, scale = spec.get("limit", 2048), spec.get("scale", 1)
    if not isinstance(limit, int) or not 64 <= limit <= 4096 or scale not in (1, 2):
        raise ValueError("Expected limit 64..4096 and scale 1 or 2")
    for i, (a, b) in enumerate(edges):
        width = np.hypot(*(b - a))
        override = spec.get("walls", {}).get(str(i), "auto")
        texture = None
        if override == "auto":
            camera = choose_camera(spec.get("cameras", []), a, b)
            if camera:
                size = dimensions(width, height, spec.get("ppm", 96), limit)
                texture = project(read_image(folder / camera["file"]), camera, a, b, height,
                                  *size)
        elif override:
            texture = flat_photo(folder, override, width, height, limit)
        vertices = [(*a, 0), (*b, 0), (*b, height), (*a, height)]
        yield vertices, [(0, 1), (1, 1), (1, 0), (0, 0)], (
            enhance(texture, scale, limit) if texture is not None else None)
    roof = spec.get("roof")
    uv = points / bounds * [1, -1] + .5
    texture = flat_photo(folder, roof, *bounds, limit) if roof else None
    yield [(*p, height) for p in points], uv, enhance(texture, scale, limit) if texture is not None else None


def glb(surfaces):
    data = bytearray()
    views, accessors, images, materials, primitives = [], [], [], [], []

    def view(raw):
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
        data.extend(raw)
        data.extend(bytes(-len(data) % 4))
        return len(views) - 1

    def attribute(values, kind):
        array = np.asarray(values, dtype="<f4")
        accessors.append(dict(bufferView=view(array.tobytes()), componentType=5126, count=len(array),
                              type=kind, min=array.min(0).tolist(), max=array.max(0).tolist()))
        return len(accessors) - 1

    for vertices, uv, texture in surfaces:
        # ENU to glTF Y-up, indexed triangles for the mod's triangle reader.
        p = np.array([(x, z, -y) for x, y, z in vertices])
        n = np.cross(p[1] - p[0], p[2] - p[0])
        idx = [j for i in range(1, len(p) - 1) for j in (0, i, i + 1)]
        attrs = dict(POSITION=attribute(p, "VEC3"),
                     NORMAL=attribute(np.tile(n / np.linalg.norm(n), (len(p), 1)), "VEC3"),
                     TEXCOORD_0=attribute(uv, "VEC2"))
        pbr = dict(metallicFactor=0, roughnessFactor=1)
        if texture is not None:
            pbr["baseColorTexture"] = dict(index=len(images))
            images.append(dict(bufferView=view(cv2.imencode(".png", texture)[1].tobytes()), mimeType="image/png"))
        else:
            pbr["baseColorFactor"] = [.45, .41, .36, 1]
        accessors.append(dict(bufferView=view(np.asarray(idx, "<u2").tobytes()), componentType=5123,
                              count=len(idx), type="SCALAR"))
        primitives.append(dict(attributes=attrs, indices=len(accessors) - 1, material=len(materials)))
        materials.append(dict(pbrMetallicRoughness=pbr))
    if not images:
        raise ValueError("No visible photos. Check camera positions and wall overrides.")
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
               meshes=[dict(primitives=primitives)], buffers=[dict(byteLength=len(data))],
               bufferViews=views, accessors=accessors, materials=materials, images=images,
               textures=[dict(source=i) for i in range(len(images))])
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(data), len(header), 0x4E4F534A)
            + header + struct.pack("<I4s", len(data), b"BIN\0") + data)


def bake(source, output):
    spec = json.loads(source.read_text(encoding="utf-8"))
    lat, lon = float(spec["lat"]), float(spec["lon"])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid WGS84 position")
    read_image.cache_clear()
    model = glb(faces(spec, source.parent))
    name = "photo_" + hashlib.sha256(struct.pack("<dd", lat, lon) + model).hexdigest()[:16] + ".glb"
    output.mkdir(parents=True, exist_ok=True)
    catalog = output / "local_models.json"
    entries = json.loads(catalog.read_text(encoding="utf-8")) if catalog.exists() else []
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
        raise ValueError("Expected a list of local models")
    entry = dict(file=name, lat=lat, lon=lon, title=spec.get("title", source.stem))
    for i, old in enumerate(entries):
        if (old.get("lat"), old.get("lon")) == (lat, lon):
            if not old.get("file", "").startswith("photo_"):
                raise ValueError("Another local model already occupies this location")
            entries[i] = entry
            break
    else:
        entries.append(entry)
    (output / name).write_bytes(model)
    tmp = catalog.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(catalog)
    return output / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Local model folder (threedmr_cache)")
    args = parser.parse_args()
    print(bake(args.source, args.output))
