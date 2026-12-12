"""Offline checks for source selection, rights metadata and input normalization."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import street_location as loc
import photo_pack


class SourceTest(unittest.TestCase):
    def test_commons(self):
        item = {"pageid": 123, "imageinfo": [{"width": 4096, "height": 2048}]}
        meta = dict(ProjectionType="equirectangular", PoseHeadingDegrees="45", GPSLatitude=59., GPSLongitude=30.)
        photo = dict(metadata=[dict(name=k, value=v) for k, v in meta.items()],
                     extmetadata={"Artist": {"value": "<a>Photographer</a>"}, "LicenseShortName": {"value": "CC BY 4.0"}},
                     url="https://upload.wikimedia.org/picture.jpg", timestamp="time", descriptionurl="source")
        with patch.object(loc, "commons_query", side_effect=[[item], [dict(pageid=123, imageinfo=[photo])]]), \
                patch.object(loc.time, "sleep"):
            records = loc.commons(59., 30., 10)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][-1]["author"], "Photographer")
        self.assertEqual(records[0][-1]["heading"], 45)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "city"
            folder.mkdir()
            image = folder / "commons-123-hd.jpg"
            Image.new("RGB", (1024, 512), (128, 112, 100)).save(image)
            self.assertIsNone(loc.download(records, folder, 1, 10, 2, "hd"))
            Image.new("RGB", (1024, 512), (180, 190, 220)).save(image)
            manifest = loc.download(records, folder, 1, 10, 2, "hd")
            self.assertIn("CC BY 4.0", manifest.read_text())
            pack = photo_pack.build(loc.combine(root), root, 1024, 512)
            self.assertTrue(pack.exists())

    def test_panoramax(self):
        properties = {"license": "CC-BY-SA-4.0", "geovisio:producer": "Photographer", "view:azimuth": 0,
                      "pers:interior_orientation": {"field_of_view": 360}}
        item = dict(id="00000000-0000-0000-0000-000000000001", geometry={"coordinates": [37., 55.]},
                    properties=properties)
        self.assertEqual(len(loc.candidates([item], 55, 37, 10)), 1)
        for key, value in [("pers:pitch", 60), ("license", None), ("view:azimuth", None),
                           ("pers:interior_orientation", {"field_of_view": 90})]:
            self.assertFalse(loc.candidates([dict(item, properties={**properties, key: value})], 55, 37, 10))

    def test_host(self):
        for url in ["file:///tmp/x", "https://example.org/a.jpg", "http://upload.wikimedia.org/"]:
            with self.assertRaises(ValueError):
                loc.fetch(url, 100)


if __name__ == "__main__":
    unittest.main()
