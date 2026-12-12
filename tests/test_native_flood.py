from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import joblib
import numpy as np
import rasterio
from rasterio.transform import from_origin
from sklearn.dummy import DummyClassifier

from benchmark_geoid import checked_manifest, counts, metrics
from flood_scene import SCHEMA
from map_flood import run


class NativeFloodTests(unittest.TestCase):
    def test_activation_cannot_cross_splits(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "manifest.json"
            path.write_text(json.dumps({"tiles": [
                {"tile": "EMSR10-1-0", "event": "EMSR10", "split": "train", "tree": "geoid-flood"},
                {"tile": "EMSR11-1-0", "event": "EMSR11", "split": "val", "tree": "geoid-flood"},
                {"tile": "EMSR10-1-1", "event": "EMSR10", "split": "test", "tree": "geoid-flood"},
            ]}))
            with self.assertRaisesRegex(ValueError, "activation"):
                checked_manifest(path)

    def test_flood_only_metrics_treat_permanent_water_as_negative(self):
        target = np.array([[0, 1, 2, 255]])
        output = np.array([[0, 1, 1, 1]], dtype=bool)
        scores = metrics(counts(target, output, target != 255, target != 255))
        self.assertEqual(scores["flood_iou"], 0.5)
        self.assertEqual(scores["permanent_false_positive_fraction"], 1.0)
        self.assertEqual(scores["eligible"], 3)
        empty = metrics(counts(target, output, target < 0, target != 255))
        self.assertIsNone(empty["flood_iou"])
        self.assertEqual(empty["coverage"], 0)

    def test_native_geotiff_routing_and_missing_sensor_values(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            transform = from_origin(600000, 5000000, 10, 10)

            def raster(name, data, grid=transform):
                path = root / name
                with rasterio.open(path, "w", driver="GTiff", count=data.shape[0], height=data.shape[1],
                                   width=data.shape[2], dtype=data.dtype, crs="EPSG:32632",
                                   transform=grid) as stream:
                    stream.write(data)
                return path

            radar = np.full((2, 2, 3), .002, dtype=np.float32)
            radar[0, 1, 0] = 0
            pre = raster("pre.tif", radar)
            post = raster("post.tif", radar)
            optical = raster("optical.tif", np.full((12, 2, 3), 1400, dtype=np.uint16))
            cloud = raster("cloud.tif", np.array([[[0, 1, 3], [0, 255, 0]]], dtype=np.uint8))
            model = root / "flood.joblib"
            joblib.dump({"schema": SCHEMA, "thresholds": {"radar": .95, "fusion": .5},
                         "models": {
                             "radar": DummyClassifier(strategy="constant", constant=1).fit(np.zeros((2, 7)), [0, 1]),
                             "fusion": DummyClassifier(strategy="constant", constant=0).fit(np.zeros((2, 13)), [0, 1]),
                         }}, model)
            result = run(model, pre, post, root / "output", optical=optical, cloud=cloud, window=2, threads=1)
            self.assertEqual(result["predicted_pixels"], 5)
            self.assertEqual(result["radar_fallback_pixels"], 3)
            self.assertEqual(result["predicted_flood_pixels"], 3)
            self.assertEqual(result["cloud_or_shadow_pixels"], 2)
            self.assertEqual(result["near_threshold_pixels"], 3)
            with rasterio.open(root / "output" / "flood.tif") as mask:
                np.testing.assert_array_equal(mask.read(1), [[0, 1, 1], [255, 1, 0]])
                self.assertEqual(mask.transform, transform)
            with rasterio.open(root / "output" / "quality.tif") as flags:
                np.testing.assert_array_equal(flags.read(1), [[0, 7, 7], [255, 11, 0]])
            bad = raster("off-grid.tif", radar, from_origin(600010, 5000000, 10, 10))
            with self.assertRaisesRegex(ValueError, "grid"):
                run(model, bad, post, root / "off-grid", threads=1)
            self.assertFalse((root / "off-grid").exists())


if __name__ == "__main__":
    unittest.main()
