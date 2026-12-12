"""Near building colour maps from indexed, level, equirectangular street photos.

An optional immutable pack beside threedmr_cache. Workers map only the selected source images.
One mipmapped BC1 atlas per road tile, collected with its manifest by revisit.shapes_in.
"""
import hashlib
import logging
import math
import os
import struct
from functools import lru_cache

import numpy as np

import dmath
import dnp
import fast

PACK = "streetphotos.bne"
HEADER = struct.Struct("<8sIII32s")  # magic, number, width, atlas edge, payload SHA-256
MAGIC = b"BNE360v3"
INDEX = np.dtype([(name, "<f8") for name in ("lat", "lon", "height", "heading", "axis", "keep_base")])
FORMAT = 1
RANGE = 55.0
MAX_CAMERAS = 32
MAX_IMAGES = 6
MAX_WALLS = 16
log = logging.getLogger("earthd.streetphotos")


@lru_cache(maxsize=4)
def _index(path, stamp, size, inode):
    with open(path, "rb") as f:
        magic, count, width, edge, digest = HEADER.unpack(f.read(HEADER.size))
        if (magic != MAGIC or width not in (1024, 2048, 4096, 8192) or edge not in (512, 1024, 2048)
                or not 1 <= count <= 1000000 or size != HEADER.size + count * (INDEX.itemsize + width * width * 2)):
            raise ValueError("invalid panorama pack dimensions")
        rows = np.fromfile(f, INDEX, count)
        if (len(rows) != count or not np.isfinite(rows.view("<f8")).all()
                or np.any(np.diff(rows["lat"]) < 0) or np.any(np.abs(rows["lat"]) > 90)
                or np.any(np.abs(rows["lon"]) > 180) or np.any(np.abs(rows["heading"]) > 360)
                or np.any(np.abs(rows["height"]) > 12) or np.any(np.abs(rows["axis"]) > 90)):
            raise ValueError("invalid panorama index")
    return path, rows, width, edge, digest.hex()


def pack(root):
    if not root:
        return None
    path = os.path.join(root, PACK)
    try:
        s = os.stat(path)
        return _index(path, s.st_mtime_ns, s.st_size, s.st_ino)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, struct.error) as error:
        log.warning("Ignoring %s: %s", path, error)
        return None


def key(root, frame=None, box=None):
    p = pack(root)
    if p and frame is not None and not nearby(p, frame, box):
        return ()
    return (("streetphotos", FORMAT, *p[2:]),) if p else ()


def nearby(p, frame, box):
    _, rows, _, _, _ = p
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic((x0 + x1) / 2, (y0 + y1) / 2)
    reach = math.hypot(x1 - x0, y1 - y0) / 2 + RANGE + 64
    delta = reach / 109000
    lo, hi = np.searchsorted(rows["lat"], [lat - delta, lat + delta])
    sub = rows[lo:hi]
    dl = np.abs((sub["lon"] - lon + 180) % 360 - 180)
    idx = np.flatnonzero(dl <= delta / max(1e-8, float(dnp.cos(math.radians(min(90, abs(lat) + delta)))))) + lo
    if not len(idx):
        return []
    x, y, _ = frame.geodetic_to_enu(rows["lat"][idx], rows["lon"][idx])
    dx = np.maximum(0, np.maximum(x0 - x, x - x1))
    dy = np.maximum(0, np.maximum(y0 - y, y - y1))
    distance = dx * dx + dy * dy
    order = np.argsort(distance, kind="stable")
    order = order[distance[order] <= dnp.sq(RANGE + 64)]
    if len(order) > MAX_CAMERAS:
        # Keep coverage across a dense neighbourhood instead of the first street by latitude.
        inside = order[distance[order] == 0]
        if len(inside) > MAX_CAMERAS:
            order = inside[np.arange(MAX_CAMERAS) * len(inside) // MAX_CAMERAS]
    return [(int(idx[i]), float(x[i] - x0), float(y[i] - y0)) for i in order[:MAX_CAMERAS]]


def project(image, a, b, height, camera, edge, pad=0):
    # The existing native imagery warp interpolates a regular grid of panorama coordinates.
    # Unwrap bearings before interpolation. At the seam the second pass fills the transparent half.
    x, y, z, heading = camera
    cells = min(64, edge // 8)
    u = np.clip((np.linspace(0, edge, cells + 1) - pad) / (edge - 2 * pad), 0, 1)
    east, north = a[:, None] + (b - a)[:, None] * u
    distance = dnp.hypot(east - x, north - y)
    angle = dnp.arctan2(east - x, north - y) / (2 * math.pi) - heading / 360 + .5
    start = angle[0] % 1
    col = start + ((angle - angle[0] + .5) % 1 - .5)
    row = .5 - dnp.arctan2((height * (1 - u[:, None]) - z), distance) / math.pi
    w = image.shape[1]
    qx = np.broadcast_to(col * w, row.shape).copy()
    qy = row * image.shape[0]
    def warp(xs):
        return fast._ef.mesh_warp(image, xs, qy, cells, edge // cells, edge)
    out = warp(qx)
    if col.min() < 0 or col.max() >= 1:
        other = warp(qx + (w if col.min() < 0 else -w))
        np.maximum(out, other, out=out)
    return out[:, :, :3]


def visible(camera, a, b, segments):
    """Reject a facade if another edge cuts any of three sight lines."""
    x, y = camera
    sx, sy, dx, dy = segments
    rx, ry = sx - x, sy - y
    numerator = rx * dy - ry * dx
    for t in (.1, .5, .9):
        vx, vy = a + t * (b - a) - camera
        det = vx * dy - vy * dx
        along = rx * vy - ry * vx
        if np.any((numerator * det > 0) & (np.abs(numerator) < .995 * np.abs(det))
                  & (along * det >= 0) & (np.abs(along) <= np.abs(det))):
            return False
    return True


def select(items, cameras, blockers=()):
    """Return a bounded list of (spec, wall, camera) assignments, best views first."""
    import buildings
    rings = [(s, np.asarray(buildings.drawn_ring(s), float)[:, :2]) for s, _, _ in items
             if s.ring is not None and len(s.ring) >= 3 and not s.fr_house and not s.deck and not s.ship]
    if not rings:
        return []
    a = np.concatenate([r for _, r in rings])
    b = np.concatenate([np.roll(r, -1, axis=0) for _, r in rings])
    owners = np.repeat(np.arange(len(rings)), [len(r) for _, r in rings])
    d = b - a
    lengths = dnp.hypot(d[:, 0], d[:, 1])
    mid = (a + b) / 2
    segments = (*a.T, *d.T)
    if blockers:
        starts = np.concatenate(blockers)
        ends = np.concatenate([np.roll(r, -1, axis=0) for r in blockers])
        segments = (*np.concatenate((a, starts)).T, *np.concatenate((d, ends - starts)).T)
    candidates = []
    for image, x, y in cameras:
        vx, vy = x - mid[:, 0], y - mid[:, 1]
        depth = (vx * d[:, 1] - vy * d[:, 0]) / np.maximum(lengths, .001)
        dist2 = vx * vx + vy * vy
        # A long wall can start directly opposite the camera with its midpoint off to one side.
        # Test incidence at the closest point as well as the centre, limiting distortion at the ends.
        along = np.abs(vx * d[:, 0] + vy * d[:, 1]) / np.maximum(lengths, .001)
        good = ((lengths >= 2) & (lengths <= 65) & (depth >= 1.5) & (dist2 < RANGE * RANGE)
                & (along < lengths * .5 + depth * .85) & (along + lengths * .5 < depth * 5.2)
                & (lengths < 5 * depth))
        ids = np.flatnonzero(good)
        # Prioritise walls that actually span many source pixels. The angle between the
        # two endpoint rays is atan2(abs(cross), dot). Downweight steep side views.
        span = dnp.arctan2(depth[ids] * lengths[ids], dist2[ids] - .25 * lengths[ids] * lengths[ids])
        quality = span * (.5 + .5 * depth[ids] / np.sqrt(dist2[ids]))
        for j in np.argsort(-quality, kind="stable")[:MAX_WALLS]:
            if span[j] >= .12:
                candidates.append((-quality[j], ids[j], image, x, y))
    used, seen, chosen = set(), set(), []
    for _, i, image, x, y in sorted(candidates)[:MAX_WALLS * 8]:
        if i in seen or (image not in used and len(used) >= MAX_IMAGES):
            continue
        spec = rings[owners[i]][0]
        if (not spec.height or not 2 <= spec.height <= 55 or (spec.min_h or 0) > .5
                or not visible((x, y), a[i], b[i], segments)):
            continue
        seen.add(i)
        used.add(image)
        chosen.append((spec, a[i], b[i], image, x, y))
        if len(chosen) == MAX_WALLS:
            break
    return chosen


def layout(n, edge):
    """Large cells for the best views, then fill the remaining quadrants. No empty lower half for pairs."""
    if n == 1:
        return edge, [(0, 0, edge)]
    half = edge // 2
    if n == 2:
        return half, [(0, 0, half), (half, 0, half)]
    big = min(4, (16 - n) // 3)
    cells = []
    for q in range(4):
        x, y = q % 2 * half, q // 2 * half
        if q < big:
            cells.append((x, y, half))
        else:
            cells.extend((x + i % 2 * half // 2, y + i // 2 * half // 2, half // 2) for i in range(4))
    return edge, cells[:n]


class Atlas:
    def __init__(self, p, chosen):
        path, rows, width, edge, _ = p
        atlas_height, slots = layout(len(chosen), edge)
        self.walls = {}
        self.rgb = np.empty((atlas_height, edge, 3), np.uint8)
        self.rgb[:] = (125, 120, 115)
        # One source mapping at a time. The index and raw pixels are in the same immutable file.
        offset = HEADER.size + len(rows) * INDEX.itemsize
        last = None
        for slot, (spec, a, b, index, x, y) in sorted(enumerate(chosen), key=lambda v: v[1][3]):
            left, top, cell = slots[slot]
            pad = max(8, cell // 64)
            if last != index:
                image = np.memmap(path, np.uint8, "r", offset + index * width * width * 2,
                                  shape=(width // 2, width, 4))
                last = index
            row = rows[index]
            heading = row["heading"]
            if row["axis"] >= 0:
                # Quantised magnetic headings are common on older cameras. Match the closest
                # perpendicular street axis, leaving the measured bearing alone if ambiguous.
                normal = math.degrees(dmath.atan2(a[1] - b[1], b[0] - a[0]))
                correction = (normal - heading - row["axis"] + 45) % 90 - 45
                if abs(correction) < 32:
                    heading += correction
            patch = project(image, a, b, spec.height, (x, y, row["height"], heading), cell, pad)
            dst = self.rgb[top:top + cell, left:left + cell]
            dst[:] = patch
            self.walls.setdefault(id(spec), []).append((a, b, left + pad, top + pad, cell - 2 * pad, row["keep_base"]))
        self.used = False

    def apply(self, spec, z_eave, positions, uvs, mid, mats, material):
        walls = self.walls.get(id(spec))
        if not walls:
            return
        xyz = positions.reshape(-1, 4, 3)
        uv = uvs.reshape(-1, 4, 2)
        slot = len(mats)
        mats.append((material, (255, 255, 255, 255)))
        h, w = self.rgb.shape[:2]
        for a, b, left, top, span, keep_base in walls:
            dx, dy = b - a
            length2 = dx * dx + dy * dy
            x, y = xyz[:, :, 0] - a[0], xyz[:, :, 1] - a[1]
            u = (x * dx + y * dy) / length2
            # Include the slightly proud window quads on plain walls. Never change geometry.
            hit = np.all((np.abs(x * dy - y * dx) <= .075 * math.sqrt(length2))
                         & (u >= -.001) & (u <= 1.001), axis=1)
            # For street photos with traffic, preserve the original ground-floor windows and doors.
            if keep_base:
                hit &= xyz[:, :, 2].min(axis=1) > z_eave - spec.height + 1
            if np.any(hit):
                self.used = True
                mid[hit] = slot
                uv[hit, :, 0] = (left + np.clip(u[hit], 0, 1) * span) / w
                uv[hit, :, 1] = 1 - (top + np.clip((z_eave - xyz[hit, :, 2]) / spec.height, 0, 1) * span) / h

    def save(self, out_dir, vfs_dir):
        import imagery
        import staging
        data = imagery.encode_dds(self.rgb, srgb=True)
        name = "bne_photo_" + hashlib.sha256(data).hexdigest()[:20]
        with staging.staged_write(os.path.join(out_dir, name + ".dds")) as tmp:
            with open(tmp, "wb") as f:
                f.write(data)
        return {"material": name, "texture": f"{vfs_dir}/{name}.dds"}


def prepare(root, frame, box, items, nearby_rings=()):
    p = pack(root)
    if not p or not items:
        return None
    cameras = nearby(p, frame, box)
    if not cameras:
        return None
    # Reuse neighbouring footprints already read for street furniture, without another network request.
    x0, y0, x1, y1 = box
    blockers = []
    for ring in nearby_rings:
        cx, cy = ring.mean(axis=0)[:2]
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            blockers.append(ring[:, :2] - [x0, y0])
    chosen = select(items, cameras, blockers)
    return Atlas(p, chosen) if chosen else None
