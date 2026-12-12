# Street photos for streamed buildings

This fork projects level 360° images onto walls while the world server builds near road tiles. A photo pack is optional.
The server uses the ordinary building mesh, a single additional texture atlas per covered tile, the existing
collision mesh and the original distant detail. Without a local pack or a suitable view, the ordinary mod still works.

## Быстрый запуск на Windows

1. Распакуйте архив сборки в отдельную папку. Для этой версии нужны и сервер, и Lua-файлы из одного архива.
   Установите 64-разрядный Python 3.12 и запустите `py install.py` из папки с `install.py`.
2. Остановите сервер. Если у вас есть демонстрационный архив, извлеките папку `temp` из него в пользовательский
   каталог игры. Обычно это `%LOCALAPPDATA%\BeamNG\BeamNG.drive\current`. Итоговый путь к пакету
   должен быть `current\temp\beamngEarth\streetphotos.bne`. Если уже есть свой пакет, сохраните его копию.
3. Запустите `run_server.bat`, откройте уровень BeamNG.Earth. Оставьте здания включёнными.
   Для земли можно выбрать **Ground → Aerial photos** и перезапустить сервер.
4. Для проверки демо выберите **59.935811, 30.358058** в Санкт-Петербурге, посмотрите на юг в сторону
   Жуковского, 43. В Москве выберите **55.75608, 37.61765** и посмотрите на восток.
   В демо две точки съёмки, а не полное покрытие двух городов.
5. Возможны искажения на балконах и под острым углом. Нижние этажи по умолчанию сохраняют игровые материалы
   из-за пешеходов и машин на панорамах. Для отключения уберите `streetphotos.bne` и перезапустите сервер.
   Временный каталог игры может очищаться. Сохраните исходные файлы отдельно.

## Download a location

Run from the installed project directory while the server is stopped. The installer records the user folder in
`.beamng_earth.json`. To specify it manually, pass the path ending in `temp/beamngEarth` after the coordinates.
On Linux replace `.venv\Scripts\python.exe` with `.venv/bin/python`.

```powershell
.venv\Scripts\python.exe tools\street_location.py 59.935811 30.358058 --radius 40 --count 3
.venv\Scripts\python.exe tools\street_location.py 55.75608 37.61765 --radius 60 --count 3 --include-saved
```

This opt-in command sends the specified location to Wikimedia Commons, then tries Panoramax (OSM France)
if no usable photos were found. Choose `--provider commons` or `--provider panoramax` to contact only one service.
It looks for level spherical images with camera coordinates and heading. Commons images also pass a daytime sky
heuristic. Indoor images can pass it, and overcast, covered or night scenes can be rejected. Check
`streetphotos/<lat>_<lon>/panoramas.json` and the downloaded JPEGs before sharing. Keep the photographer,
source, licence and description of changes with derived textures. Check each licence for redistribution terms.

The search is a sample. Commons returns up to 500 nearby files, Panoramax up to 100 results per search cell.
There is no guarantee of a panorama at any particular address. Downloads may be rate limited. Rerunning reuses
saved files. Searches take a radius of 1–600 metres, with a default of 12 selected photos, up to 256 per call.
Use multiple centres along longer routes. `--include-saved` rebuilds from all saved downloader manifests.
An ordinary successful run replaces the active pack with the new area. No matches leave it unchanged.
Use `--sd` for 2048-pixel sources. In HD mode the pack uses 32 MiB per photo on disk (SD 8 MiB), plus the
downloaded originals. The file is memory mapped. Only selected images are sampled on a cold build.

## Use your own or externally enhanced images

Prepare a JSON list. Paths are relative to the manifest. Each image should be level, equirectangular and 2:1.
Use WGS84 camera positions. Height is metres above the local ground, heading is the bearing of the centre column
clockwise from true north. Use `align` to correct approximate headings from horizontal edges in a street grid.
Leave it false for surveyed headings. Set `keep_base` to false for clear, unobstructed ground floors.

```json
[
  {"file":"street.jpg","lat":59.935811,"lon":30.358058,"height":2.0,"heading":247.5,"align":true,"keep_base":true}
]
```

```powershell
.venv\Scripts\python.exe tools\photo_pack.py photos.json "$env:LOCALAPPDATA\BeamNG\BeamNG.drive\current\temp\beamngEarth" --width 4096 --edge 1024 --sharpen
```

The optional sharpening is a conventional unsharp mask. The packer accepts pre-upscaled files up to an output
width of 8192. It does not infer missing detail. No street photo download, external API or neural inference
runs during a drive. The normal terrain and mapping services can still need network access.

## Rendering and tuning

* **Live** — start with `--edge 1024`. Moving into an uncached area projects the visible walls in the
  road workers. Their tile manifest references the atlas DDS. The client binds it during the governed
  building spawn and releases references when each object actually disappears.
* **Precompute** — after installing the pack and restarting, use the existing saved-area or route download
  with world content and buildings enabled. Its geotile content pass stores the same shapes and DDS for reuse.
  Areas already marked complete must have their world content built again to warm the new key.
* **Budget** — `--edge 512`, `1024`, `2048` cap a full BC1 sRGB atlas including mipmaps at about 171 KiB,
  683 KiB or 2.67 MiB. Two walls use half-height atlases. Up to 32 cameras are considered, six images sampled
  and 16 walls mapped per tile. The caps favour frame pacing on dense streets. The game also allocates memory
  for its own assets. These file sizes are not total VRAM estimates.
* **Limits** — the camera height assumes a locally flat street. Three visibility rays test nearby building
  edges within one tile. Vehicles, vegetation, overhead signs, adjacent tiles, shadows and GPS errors can all
  cause incorrect colour. The projected pixels are static. A photograph does not create recessed windows,
  reflection probes or new collision geometry. Distant buildings remain procedural. Special models and
  buildings without suitable cameras keep their existing materials.
* **Measure** — `python tools/bench_streetphotos.py --runs 40 --edge 1024` uses 160 synthetic buildings and
  16 camera positions. It measures the server's mesh generation, writing and warm replay with a hot OS file
  cache. It excludes network, map preparation, engine imports, physics and frame rendering. For the final
  in-game comparison drive the same route at the same time of day with the pack removed, installed cold and
  installed warm. Record frame-time percentiles, VRAM and loading stalls, then check a rebase and teleport.
