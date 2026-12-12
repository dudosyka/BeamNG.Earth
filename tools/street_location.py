"""Prepare a geographic street photo pack from Commons or Panoramax (OSM France), outside the driving loop."""
import argparse
import html
import io
import json
import re
import math
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
from uuid import UUID

import numpy as np
from PIL import Image

import photo_pack

API = "https://panoramax.openstreetmap.fr/api"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(path, limit):
    url = API + path if path.startswith("/") else path
    if urllib.parse.urlsplit(url).netloc not in ("upload.wikimedia.org", "commons.wikimedia.org",
                                                 "panoramax.openstreetmap.fr") or not url.startswith("https://"):
        raise ValueError("Unexpected photo origin")
    request = urllib.request.Request(url, headers={"User-Agent": "BeamNGEarthStreetPhoto/1.0 (github.com/dudosyka/BeamNG.Earth)"})
    opener = urllib.request.build_opener(NoRedirect)
    try:
        response = opener.open(request, timeout=45)
    except urllib.error.HTTPError as error:
        if error.code not in (429, 503):
            raise
        delay = error.headers.get("Retry-After", "60")
        if not delay.isdigit() or int(delay) > 120:
            raise
        print(f"Rate limited by {request.host}, waiting {delay}s", flush=True)
        time.sleep(int(delay))
        response = opener.open(request, timeout=45)
    with response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Photo service response too large")
        return data


def candidates(features, lat, lon, radius):
    records = []
    for item in features:
        props = item["properties"]
        if (props.get("license") != "CC-BY-SA-4.0" or not props.get("geovisio:producer")
                or (props.get("pers:interior_orientation") or {}).get("field_of_view") != 360
                or props.get("view:azimuth") is None
                or max(abs(props.get("pers:pitch") or 0), abs(props.get("pers:roll") or 0)) > 4):
            continue
        x, y = item["geometry"]["coordinates"][:2]
        east = (x - lon) * 111320 * math.cos(math.radians(lat))
        north = (y - lat) * 111320
        distance = math.hypot(east, north)
        if distance <= radius:
            records.append((distance, east, north, str(UUID(item["id"])), item))
    return sorted(records, key=lambda r: r[:4])


def search(lat, lon, radius):
    # Small subqueries keep dense street networks from hiding all but the middle of a large area.
    n = math.ceil(radius / 60)
    dx = radius / (111320 * math.cos(math.radians(lat)))
    dy = radius / 111320
    found = {}
    for j in range(n):
        for i in range(n):
            west, south = lon - dx + 2 * dx * i / n, lat - dy + 2 * dy * j / n
            bbox = [west, south, west + 2 * dx / n, south + 2 * dy / n]
            query = urllib.parse.urlencode(dict(bbox=",".join(f"{p:.8f}" for p in bbox), limit=100))
            page = json.loads(fetch("/search?" + query, 16 << 20))
            found.update((item["id"], item) for item in page["features"])
            time.sleep(.5)
    return candidates(found.values(), lat, lon, radius)


def commons_query(**params):
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(action="query", format="json", **params))
    result = json.loads(fetch(url, 20 << 20))
    if "error" in result:
        raise ValueError(result["error"].get("info"))
    return result.get("query", {}).get("pages", {}).values()


def commons(lat, lon, radius):
    # Filter by aspect before fetching expensive XMP data. Use the camera position, not the pictured subject.
    pages = commons_query(generator="geosearch", ggsnamespace=6, ggsradius=max(10, math.ceil(radius)), ggslimit=500,
                          ggscoord=f"{lat}|{lon}", prop="imageinfo", iiprop="size")
    ids = []
    for page in pages:
        info = page.get("imageinfo", [{}])[0]
        if info.get("width", 0) >= 2048 and info["width"] == 2 * info["height"]:
            ids.append(str(page["pageid"]))
    records = []
    for start in range(0, len(ids), 20):
        time.sleep(.5)
        for page in commons_query(pageids="|".join(ids[start:start + 20]), prop="imageinfo",
                                  iiprop="url|metadata|extmetadata|timestamp"):
            info = page["imageinfo"][0]
            meta = {r["name"]: r["value"] for r in info.get("metadata", [])}
            ext = info.get("extmetadata", {})
            rights = ext.get("LicenseShortName", {}).get("value", "")
            if (str(meta.get("ProjectionType")).lower() != "equirectangular"
                    or not re.fullmatch(r"CC (?:BY(?:-SA)? [1-4]\.0|BY(?:-SA)? 2\.5)|CC0", rights)
                    or not all(k in meta for k in ("GPSLatitude", "GPSLongitude", "PoseHeadingDegrees"))):
                continue
            y, x, heading = (float(meta[k]) for k in ("GPSLatitude", "GPSLongitude", "PoseHeadingDegrees"))
            east = (x - lon) * 111320 * math.cos(math.radians(lat))
            north = (y - lat) * 111320
            distance = math.hypot(east, north)
            author = html.unescape(re.sub("<[^>]+>", "", ext.get("Artist", {}).get("value", "")))
            if distance <= radius and author:
                item = dict(lat=y, lon=x, heading=heading, author=author, url=info["url"],
                            date=info["timestamp"], source=info["descriptionurl"],
                            license=ext.get("LicenseUrl", {}).get("value", rights))
                records.append((distance, east, north, "commons-" + str(page["pageid"]), item))
    return sorted(records, key=lambda r: r[:4])


def looks_outdoors(img):
    # A conservative daylight prior for Commons, where indoor photos also carry street GPS.
    sky = np.asarray(img.resize((256, 128)).convert("RGB"), float)[:10]
    red, green, blue = sky.mean(axis=(0, 1))
    return blue >= 135 and blue >= red - 3 and blue >= green - 5


def download(records, folder, count, spacing, height, resolution):
    folder.mkdir(exist_ok=True, parents=True)
    rows, seen = [], set()
    # Exhaust useful cached images before consuming the provider's download allowance.
    records = sorted(records, key=lambda r: not (folder / f"{r[3]}-{resolution}.jpg").exists())
    limited = False
    for _, x, y, uid, item in records[:count * 3]:
        cell = (math.floor(x / spacing), math.floor(y / spacing))
        if cell in seen:
            continue
        if uid.startswith("commons-"):
            row = dict(item)
            url = row.pop("url")
        else:
            url = API + f"/pictures/{uid}/{resolution}.jpg"
            props = item["properties"]
            lon, lat = item["geometry"]["coordinates"][:2]
            row = dict(lat=lat, lon=lon, heading=props["view:azimuth"], author=props["geovisio:producer"],
                       date=props.get("datetime"), source=url, license=LICENSE)
        path = folder / f"{uid}-{resolution}.jpg"
        if not path.exists():
            if limited:
                continue
            print(f"Loading {uid} from {urllib.parse.urlsplit(url).netloc}", flush=True)
            time.sleep(2)
            try:
                data = fetch(url, 40 << 20)
            except urllib.error.HTTPError as error:
                if error.code in (429, 503):
                    print("Rate limit reached, keeping the available pictures")
                    limited = True
                    continue
                if error.code in (404, 410):
                    continue
                raise
            with Image.open(io.BytesIO(data)) as img:
                if img.format != "JPEG" or img.width != 2 * img.height:
                    continue
                img.verify()
            path.write_bytes(data)
        if uid.startswith("commons-"):
            with Image.open(path) as img:
                if not looks_outdoors(img):
                    print(f"Skipping possible interior {uid}")
                    continue
        rows.append(dict(row, file=path.name, height=height, align=True, keep_base=True, changes="Resampled, sharpened, projected onto walls"))
        seen.add(cell)
        if len(rows) >= count:
            break
    if not rows:
        return None
    manifest = folder / "panoramas.json"
    manifest.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def combine(folder):
    photos = {}
    for location in sorted(folder.glob("*/panoramas.json")):
        for record in json.loads(location.read_text(encoding="utf-8")):
            photo = location.parent / record["file"]
            photos[record["source"]] = dict(record, file=photo.relative_to(folder).as_posix())
    manifest = folder / "combined.json"
    manifest.write_text(json.dumps(list(photos.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lat", type=float)
    parser.add_argument("lon", type=float)
    parser.add_argument("root", type=Path, nargs="?", help="User folder's temp/beamngEarth directory")
    parser.add_argument("--radius", type=float, default=60, help="metres")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--spacing", type=float, default=12)
    parser.add_argument("--height", type=float, default=2)
    parser.add_argument("--provider", choices=("commons", "panoramax", "auto"), default="auto")
    parser.add_argument("--include-saved", action="store_true", help="Compile all previously downloaded locations too")
    parser.add_argument("--sd", action="store_true", help="2048 px sources instead of HD")
    parser.add_argument("--edge", type=int, default=1024, choices=[512, 1024, 2048])
    args = parser.parse_args()
    if not (-89 < args.lat < 89 and -180 <= args.lon <= 180 and 0 < args.radius <= 600
            and 1 <= args.count <= 256 and args.spacing > 0 and .3 <= args.height <= 12):
        parser.error("Check centre, radius (0..600 m), count (1..256), grid spacing and camera height")
    if args.root is None:
        config = Path(__file__).resolve().parents[1] / ".beamng_earth.json"
        if not config.exists():
            parser.error("Pass a temp/beamngEarth directory or run install.py first")
        args.root = Path(json.loads(config.read_text(encoding="utf-8"))["user_dir"]) / "temp" / "beamngEarth"
    folder = args.root / "streetphotos" / f"{args.lat}_{args.lon}"
    providers = {"commons": commons, "panoramax": search}
    manifest = None
    for name in providers if args.provider == "auto" else [args.provider]:
        try:
            records = providers[name](args.lat, args.lon, args.radius)
            manifest = download(records, folder, args.count, args.spacing, args.height, "sd" if args.sd else "hd")
        except (OSError, ValueError, KeyError) as error:
            print(f"{name} unavailable: {error}")
        if manifest:
            break
    if not manifest:
        parser.exit(1, "No usable panoramas found. The active pack is unchanged.\n")
    if args.include_saved:
        manifest = combine(folder.parent)
    pack = photo_pack.build(manifest, args.root, 2048 if args.sd else 4096, args.edge, sharpen=True)
    print(f"{pack} ({pack.stat().st_size / 1048576:.1f} MiB)\nSource credits and licenses: {manifest}")


if __name__ == "__main__":
    main()
