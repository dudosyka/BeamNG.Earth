"""Offline converter tests. Include server on PYTHONPATH for the real tile bake."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

import photo_building as pb


class PhotoBuildingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "temp/beamngEarth"
        self.output = self.cache / "threedmr_cache"
        self.source = self.root / "house.json"
        self.spec = dict(lat=55, lon=37, height=4, outline=[[-2, -1], [2, -1], [2, 1], [-2, 1]],
                         cameras=[dict(xyz=[0, -4, 2], heading=180, file="p.png")], ppm=16)
        self.photo = np.zeros((128, 256, 3), np.uint8)
        self.photo[:, :, 0] = np.arange(128)[:, None]
        self.photo[:, :, 1] = np.arange(256)
        self.photo[:, 90:166, 2] = 255
        cv2.imwrite(str(self.root / "p.png"), self.photo)

    def bake(self):
        self.source.write_text(json.dumps(self.spec))
        return pb.bake(self.source, self.output)

    def test_wrap_and_direction(self):
        camera = self.spec["cameras"][0]
        img = pb.project(self.photo, camera, np.array([-2, -1]), np.array([2, -1]), 4, 65, 65)
        self.assertEqual(img[:, :, 2].max(), 0)
        self.assertLess(img[0, 32, 0], img[-1, 32, 0])
        self.assertGreater(img[32, 0, 1], 200)
        self.assertLess(img[32, -1, 1], 50)
        self.assertAlmostEqual(int(img[32, 32, 1]), 128, delta=1)

    def test_look_angle(self):
        a, b = np.array(self.spec["outline"][:2])
        good = self.spec["cameras"][0]
        self.assertIs(pb.choose_camera([dict(xyz=[0, 3, 2]), good, dict(xyz=[8, -4, 2])], a, b), good)
        self.assertIsNone(pb.choose_camera([good], b, a))

    def test_reject_bad_outline(self):
        self.spec["outline"].reverse()
        with self.assertRaises(ValueError):
            self.bake()
        self.assertFalse(self.output.exists())

    def test_perspective_wall_and_roof(self):
        shot = dict(file="p.png", corners=[[20, 10], [200, 15], [190, 110], [30, 95]])
        self.spec.update(walls={"0": shot}, roof=shot)
        front, *_, roof = pb.faces(self.spec, self.root)
        for surface, aspect in [(front, 1), (roof, 2)]:
            img = surface[2]
            self.assertAlmostEqual(img.shape[1] / img.shape[0], aspect, delta=.02)
            for x, y, (u, v) in zip([0, -1, -1, 0], [0, 0, -1, -1], shot["corners"]):
                np.testing.assert_array_equal(img[y, x], self.photo[v, u])
        shot["corners"].reverse()
        with self.assertRaises(ValueError):
            self.bake()

    def test_catalog(self):
        self.output.mkdir(parents=True)
        other = dict(file="tower.stl", lat=1, lon=2)
        catalog = self.output / "local_models.json"
        catalog.write_text(json.dumps([other]))
        first = self.bake()
        self.assertEqual(first, self.bake())
        self.spec["scale"] = 2
        second = self.bake()
        self.assertNotEqual(first, second)
        entries = json.loads(catalog.read_text())
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0], other)
        self.assertEqual(entries[1]["file"], second.name)

    def test_real_tile(self):
        import buildings
        import geodesy
        import threedmr as t

        self.spec.update(scale=2, walls={"1": "p.png"}, roof="p.png")
        self.bake()
        before = t.local_signature(str(self.cache))
        cv2.imwrite(str(self.root / "p.png"), 255 - self.photo)
        self.bake()
        self.assertNotEqual(before, t.local_signature(str(self.cache)))
        entry, = t.local_models(str(self.cache))
        p, uv, tris, normals, textures, slots = t.load_local_model(str(self.cache), entry)
        np.testing.assert_allclose(np.ptp(p, axis=0), [4, 2, 4])
        np.testing.assert_allclose(normals[0], [0, -1, 0])
        np.testing.assert_allclose(normals[-1], [0, 0, 1])
        np.testing.assert_allclose(uv[:4], [[0, 0], [1, 0], [1, 1], [0, 1]])
        self.assertEqual(len(tris), 10)
        self.assertEqual(len(set(slots)), 5)
        session = self.cache / "test"
        session.mkdir()
        materials = self.root.joinpath(*t.MOD_MATERIALS_REL)
        materials.mkdir(parents=True)
        custom = [dict(id=entry["id"], local=entry, xy=[0, 0])]
        entries, radii, _ = buildings.custom_models(
            geodesy.EnuFrame(55, 37), custom, lambda lat, lon: np.zeros_like(lat),
            str(session), "/temp/beamngEarth/test")
        self.assertEqual(len(radii), 1)
        self.assertTrue((self.root / entries[0]["shape"].lstrip("/")).is_file())
        mats = json.loads((materials / t.MATERIALS_FILE).read_text())
        self.assertEqual(len(mats), 5)
        for i in [0, 1, 4]:
            name = f"threedmr_{entry['id']}_{i}"
            path = self.root / mats[name]["Stages"][0]["colorMap"].lstrip("/")
            self.assertEqual(path.read_bytes(), textures[i][0])
            if i == 0:
                self.assertEqual(cv2.imread(str(path)).shape, (128, 128, 3))


if __name__ == "__main__":
    unittest.main()
