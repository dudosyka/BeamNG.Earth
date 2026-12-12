# Photo buildings (experimental, offline)

Use a street panorama for a wall and an aerial photo for the roof. The converter produces a textured GLB
for [the local model loader](../local_models/README.md). The server turns it into a static mesh, PNG colour
maps and materials. No network calls, in-game scripting or server package changes are needed. For the ground
itself, select **Ground → Aerial photos** and restart the world server. Coverage varies by region.

## Try one facade

Use a separate Python environment with NumPy and opencv-python-headless (or opencv-python). The latter is
only for the converter. Save this as `example.json` next to `street.jpg`. For this calibration use the
[8K tonemapped JPG of Cobblestone Parish Road](https://polyhaven.com/a/cobblestone_parish_road)
by Elvis Posa (CC0). Use images you can adapt and redistribute if sharing a pack.

```json
{
  "title": "Stone facade projection test",
  "lat": 0, "lon": 0,
  "outline": [[-6.45,-4],[6.45,-4],[6.45,4],[-6.45,4]],
  "height": 8.75,
  "cameras": [
    {"file": "street.jpg", "xyz": [-1.15,-7.4,1.31], "heading": -155.85}
  ],
  "ppm": 80, "scale": 2, "limit": 2048
}
```

```sh
python3 tools/photo_building.py example.json build/photo-demo
```

Open the GLB in a glTF viewer. The south wall shows two rows of windows across the panorama seam.
The size and pose are estimates for testing. **0,0 is a placeholder**. For in-game use set the actual
building coordinates and pass the game's `current/temp/beamngEarth/threedmr_cache` directory as the second
argument. Stop the server before updating the catalog. Run the command once per building. The tool updates
its photo entry at the same coordinates and leaves earlier GLBs on disk. To undo, remove that entry from
`local_models.json` and reload the area. Keep your own copy outside the game cache.

## Calibrate a building

* Set lat/lon to the centre of the north-aligned bounding box, WGS84 degrees. A convex outline in metres
  runs counterclockwise, east then north, with no repeated end vertex. The tool centres the bounding box.
  Height is in metres above the base. The model has a flat roof.
* Each camera needs a level 2:1 equirectangular image. Give east, north and lens height in metres relative
  to that same centre at ground level. Heading is the bearing of the middle column, clockwise from north.
  A tilted cornice usually means the heading needs adjusting. Check roof and ground alignment too.
* The tool projects each wall point into the panorama using its bearing and elevation. Among cameras on
  the outside of that wall it favours closer and more frontal views. It cannot see intervening objects.
  People, cars, reflections and shadows can remain in the texture. Inspect and retouch before sharing.
* Optional overrides below use zero-based edge numbers. Edge 0 goes from the first to the second point.
  An already rectified image fills the wall as seen from outside. A perspective image takes four pixel
  coordinates clockwise from top left, after EXIF orientation. For a roof use the NW, NE, SE and SW corners
  of the bounding box in an orthophoto. A pre-cropped north-up roof image also works. Paths are relative
  to the JSON file. A null wall disables projection on that edge.

```json
{
  "walls": {
    "0": "front-upscaled.png",
    "1": {"file": "side.jpg", "corners": [[20,10],[200,15],[190,110],[30,95]]},
    "2": null
  },
  "roof": "roof.png"
}
```

* Panorama sampling defaults to 96 pixels per metre. Scale 1 preserves the sampled resolution. Scale 2
  uses Lanczos interpolation and a mild unsharp mask, capped at the longest edge limit (64–4096, default
  2048). This cannot recover missing detail. Use scale 1 with externally enhanced textures and raise the
  limit if needed. Higher resolutions increase memory and disk use.
* The local model replaces the procedural building. Uncovered surfaces use plain material. Nearby buildings
  may be suppressed by the loader's radius. Use this for selected buildings with good coverage. Check
  adjacent buildings, collision, lighting, texture orientation and frame time in game before wider use.

## Tests

With the server dependencies and the native earthfast module built for your machine, from the repository root:

```sh
PYTHONPATH=server python3 tools/test_photo_building.py -v
```

This includes loading the GLB through the server, generating a static shape and checking the PNG files
referenced by the game materials in a temporary user folder. It does not start BeamNG.drive.
