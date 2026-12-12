"""Street panorama -> ordinary road building -> cached mesh and texture."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools")]
import blockworker
import buildings
import cdae
import geodesy
import geotiles
import imagery
import photo_pack
import revisit
import roads
import streetphotos as photos


def building(y=5, x=-5):
    ring = np.array([[x, y], [x + 10, y], [x + 10, y + 8], [x, y + 8]], float)
    return buildings.plan(ring, dict(height=7, roof_shape="flat")), 0., 0.


class StreetPhotosTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "sid"
        self.out.mkdir()
        self.vfs = "/temp/beamngEarth/sid"
        self.frame = geodesy.EnuFrame(48, 10)
        self.source = self.root / "panoramas.json"
        rgb = np.zeros((512, 1024, 3), np.uint8)
        rgb[:, :512, 0] = 255
        rgb[:, 512:, 1] = 255
        rgb[:256, :, 2] = 255
        Image.fromarray(rgb).save(self.root / "test.png")
        self.install()

    def install(self, heading=180):
        self.source.write_text(json.dumps([dict(file="test.png", lat=48, lon=10, height=2, heading=heading)]))
        return photo_pack.build(self.source, self.root, 1024, 512)

    def tile(self, out=True, items=None):
        return buildings.road_tile(self.frame, 0, 0, None, None, items=items or [building()],
                                   out_dir=str(self.out) if out else None, vfs_dir=self.vfs)[0]

    def test_write_and_revisit(self):
        base, live = self.tile(False), self.tile()
        self.assertEqual(len(live), 4)
        for i in [0, 2]:
            np.testing.assert_array_equal(live[0][0][i], base[0][0][i])
        for i in range(6):
            np.testing.assert_array_equal(live[0][0][6][i], base[0][0][6][i])
            np.testing.assert_array_equal(live[2][i], base[2][i])
        p, uv, tris, mat = live[0][0][:4]
        selected = tris[mat == len(buildings.MATERIALS)]
        self.assertTrue(len(selected))
        np.testing.assert_allclose(p[selected, 1], 5)
        self.assertTrue((uv[selected] > 0).all() and (uv[selected] < 1).all())
        roads.write_tile(str(self.out), self.vfs, 1, 0, 0, [], bld=live)
        text = (self.out / "roads_1_0_0.json").read_text()
        entry = json.loads(text)["streetPhoto"]
        shape = cdae.read(self.out / "bld_1_0_0.cdae")
        self.assertIn(entry["material"], [m["name"] for m in shape["materials"]])
        files = {f: (self.out / f).read_bytes() for f in revisit.shapes_in(text, self.vfs)}
        dds = files[Path(entry["texture"]).name]
        self.assertEqual(imagery.read_dds_info(dds)[:4], (512, 512, 10, b"DX10"))
        self.assertEqual(int.from_bytes(dds[128:132], "little"), 72)
        key = revisit.key("roadsg", *photos.key(str(self.root)))
        self.assertTrue(revisit.store(str(self.root), "roadsg", key, files))
        self.assertEqual(revisit.load(str(self.root), "roadsg", key)[0], files)
        self.install(0)
        self.assertIsNone(revisit.load(str(self.root), "roadsg", revisit.key("roadsg", *photos.key(str(self.root)))))
        self.assertNotEqual(entry["material"], self.tile()[3]["material"])

    def test_pose_and_seam(self):
        s, _, _ = building()
        atlas = photos.Atlas(photos.pack(str(self.root)), [(s, s.ring[0], s.ring[1], 0, 0, 0)])
        np.testing.assert_array_equal(atlas.rgb[60, 110], [0, 255, 255])
        np.testing.assert_array_equal(atlas.rgb[451, 390], [255, 0, 0])
        self.assertTrue(np.all(atlas.rgb[:, :, :2].max(axis=2) >= 126))

    def test_occlusion_and_limit(self):
        front, back = building(), building(20)
        chosen = photos.select([front, back], [(0, 0, 0)])
        self.assertEqual(len(chosen), 1)
        self.assertIs(chosen[0][0], front[0])
        self.assertFalse(photos.select([back], [(0, 0, 0)], [front[0].ring]))
        dense = [building(5, i * 15 - 5) for i in range(30)]
        many = photos.select(dense, [(i, i * 15, 0) for i in range(30)])
        self.assertTrue(0 < len(many) <= photos.MAX_WALLS)
        self.assertLessEqual(len({entry[3] for entry in many}), photos.MAX_IMAGES)

    def test_both_road_keys(self):
        def keys():
            k = geotiles.key(*geotiles.tile_of(48, 10))
            geo = blockworker._geo_content_key(k, 15, True, False, False, False, 0., None, "DE",
                                                models_dir=str(self.root))
            with mock.patch.object(blockworker, "_revisit_tile", side_effect=lambda *a, **kw: a[1]):
                anchor = blockworker._roads_tile_cached(1, 48, 10, 15, 0, 0, str(self.out), self.vfs,
                                                        True, .05, True, False, False, None, False, 0., None, "DE")
            return geo, anchor
        old = keys()
        self.install(90)
        self.assertTrue(all(a != b for a, b in zip(old, keys())))

    def test_geo_cold_then_other_session(self):
        gx, gy = geotiles.tile_of(48, 10)
        tile = geotiles.geobox(gx, gy)
        x, y, _ = tile.frame.geodetic_to_enu(48., 10.)
        item = building(y - tile.box[1] + 5, x - tile.box[0] - 5)
        def parts(*args, out_dir, vfs_dir, **kwargs):
            bld, _ = buildings.road_tile(tile.frame, tile, None, None, None, items=[item],
                                         out_dir=out_dir, vfs_dir=vfs_dir)
            return SimpleNamespace(bld=bld, chunks=[], dmesh=None, props=[], wires=[], park=[], tmesh=None,
                                   fuel=[], fuel_pads=[], rmesh=None, guardrail_rows=[], garage_sound=[],
                                   wells=[], ctx=None)
        def load(folder):
            out = self.root / folder
            out.mkdir()
            vfs = "/temp/beamngEarth/" + folder
            path, _, info, _ = blockworker._geo_content(gx, gy, 15, str(out), vfs, True, False, False, False,
                                                         0., None, "DE")
            data = json.loads((out / Path(path).name).read_text())
            self.assertTrue(data["streetPhoto"]["texture"].startswith(vfs + "/"))
            self.assertIn("bld", info["parts"])
            shape = cdae.read(out / Path(data["bld"]["shape"]).name)
            self.assertIn(data["streetPhoto"]["material"], [m["name"] for m in shape["materials"]])
            return (out / Path(data["streetPhoto"]["texture"]).name).read_bytes()
        with mock.patch.object(blockworker, "_s", SimpleNamespace(cache_dir=str(self.root), md=None)), \
                mock.patch.object(blockworker, "_frame_grader", return_value=None), \
                mock.patch.object(blockworker, "_md_versions", return_value=()), \
                mock.patch.object(blockworker, "_tile_parts", side_effect=parts) as builder:
            first = load("areas_scratch")
            self.assertEqual(load("new-session"), first)
            self.assertEqual(builder.call_count, 1)
            self.install(0)
            self.assertNotEqual(load("changed"), first)
            self.assertEqual(builder.call_count, 2)

    def test_layout(self):
        for count in range(1, photos.MAX_WALLS + 1):
            h, rects = photos.layout(count, 512)
            self.assertEqual(count, len(rects))
            filled = np.zeros((h, 512), int)
            for x, y, size in rects:
                self.assertLessEqual(x + size, 512)
                self.assertLessEqual(y + size, h)
                filled[y:y + size, x:x + size] += 1
            self.assertEqual(filled.max(), 1)

    def test_fallback(self):
        self.frame = geodesy.EnuFrame(50, 10)
        self.assertEqual(len(self.tile()), 3)
        self.frame = geodesy.EnuFrame(48, 10)
        with mock.patch.object(photos.Atlas, "save", side_effect=OSError("storage")), self.assertLogs("earthd.buildings"):
            fallback = self.tile()
            self.assertEqual(len(fallback), 3)
            np.testing.assert_array_equal(fallback[0][0][3], self.tile(False)[0][0][3])
        path = self.root / photos.PACK
        path.write_bytes(b"bad")
        with self.assertLogs("earthd.streetphotos"):
            self.assertEqual(len(self.tile()), 3)
        path.unlink()
        self.assertFalse(photos.key(str(self.root)))
        self.assertEqual(len(self.tile()), 3)


if __name__ == "__main__":
    unittest.main()
