"""Shared native-grid features, sensor masks, and tiled flood inference."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

MODES = ("radar", "optical_reference", "fusion")
SCHEMA = "geoid-rtc-prepost-v1"
OPTICAL_BANDS = (3, 4, 8, 11)  # green, red, NIR, SWIR1 in GEOID-Flood's L2A stack


@dataclass
class Tile:
    radar: np.ndarray
    radar_ok: np.ndarray
    optical: np.ndarray
    optical_ok: np.ndarray
    cloud: np.ndarray


def read_bands(dataset, bands, window):
    return dataset.read(bands, window=window, masked=True, out_dtype="float32").filled(np.nan)


def backscatter(pre, post, units):
    raw = np.concatenate((pre, post), axis=0)
    valid = np.isfinite(raw).all(axis=0)
    if units == "linear":
        valid &= (raw > 0).all(axis=0)
        raw[:, ~valid] = 1
        raw = 10 * np.log10(raw)
    else:
        valid &= ((raw > -90) & (raw < 35)).all(axis=0)
    before, after = raw[:2], raw[2:]
    values = np.concatenate([before, after, after - before, (after[0] - after[1])[None]], axis=0)
    return values, valid


def reflectance(bands, scale):
    optical = bands * np.float32(scale)
    valid = np.isfinite(optical).all(axis=0) & (optical > 0).any(axis=0)
    green, _, nir, swir = optical
    ndwi = (green - nir) / np.maximum(green + nir, 1e-6)
    mndwi = (green - swir) / np.maximum(green + swir, 1e-6)
    return np.concatenate([optical, ndwi[None], mndwi[None]]), valid


def vectors(tile, mode, mask):
    if mode == "radar":
        return tile.radar[:, mask].T
    if mode == "optical_reference":
        return tile.optical[:, mask].T
    if mode == "fusion":
        return np.column_stack((tile.radar[:, mask].T, tile.optical[:, mask].T))
    raise ValueError(f"Unknown sensor configuration {mode}")


class Scene:
    def __init__(self, pre, post, optical=None, cloud=None, label=None, *,
                 radar_units="linear", optical_bands=OPTICAL_BANDS, optical_scale=.0001):
        self.paths = {"pre": pre, "post": post, "optical": optical, "cloud": cloud, "label": label}
        if (optical is None) != (cloud is None):
            raise ValueError("Supply optical imagery together with its cloud/shadow mask.")
        self.radar_units, self.optical_bands, self.optical_scale = radar_units, optical_bands, optical_scale

    @classmethod
    def geoid(cls, folder: Path):
        return cls(folder / "s1rtc_pre.tif", folder / "s1rtc_post.tif",
                   folder / "s2l2a_pre.tif", folder / "cloudmask_pre.tif", folder / "label.tif")

    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.rasters = {key: self.stack.enter_context(rasterio.open(path))
                            for key, path in self.paths.items() if path is not None}
            model_grid = self.rasters["post"]
            if not model_grid.crs or not model_grid.crs.is_projected:
                raise ValueError("The post-event raster needs a projected CRS.")
            for key, source in self.rasters.items():
                if (source.crs != model_grid.crs or source.shape != model_grid.shape or
                        not source.transform.almost_equals(model_grid.transform, precision=1e-6)):
                    raise ValueError(f"{key} raster does not match the post-event grid.")
            if min(self.rasters["pre"].count, model_grid.count) < 2:
                raise ValueError("Radar inputs require VV and VH in bands 1 and 2.")
            if "optical" in self.rasters and self.rasters["optical"].count < max(self.optical_bands):
                raise ValueError("Optical raster does not contain the requested bands.")
        except (OSError, RuntimeError, ValueError):
            self.stack.close()
            raise
        return self

    def __exit__(self, *error):
        return self.stack.__exit__(*error)

    @property
    def grid(self):
        return self.rasters["post"]

    def windows(self, side):
        for row in range(0, self.grid.height, side):
            for col in range(0, self.grid.width, side):
                yield Window(col, row, min(side, self.grid.width - col), min(side, self.grid.height - row))

    def read(self, window):
        radar, radar_ok = backscatter(read_bands(self.rasters["pre"], (1, 2), window),
                                      read_bands(self.rasters["post"], (1, 2), window),
                                      self.radar_units)
        optical_ok = np.zeros_like(radar_ok)
        cloudy = np.zeros_like(radar_ok)
        optical_features = np.empty((0, *radar_ok.shape), dtype=np.float32)
        if "optical" in self.rasters:
            optical_features, present = reflectance(
                read_bands(self.rasters["optical"], self.optical_bands, window), self.optical_scale
            )
            # Raw zero is the documented clear class. Some GeoTIFFs mark it as a
            # nodata sentinel, so here we use the documented class values directly.
            qa = self.rasters["cloud"].read(1, window=window)
            cloudy = np.isin(qa, (1, 2, 3))
            optical_ok = present & (qa == 0)
        return Tile(radar, radar_ok, optical_features, optical_ok, cloudy)

    def labels(self, window):
        return self.rasters["label"].read(1, window=window)


def scores(tile, model, mode, valid):
    result = np.full(valid.shape, np.nan, dtype=np.float32)
    if valid.any():
        result[valid] = model.predict_proba(vectors(tile, mode, valid))[:, 1]
    return result


def routed(tile, bundle, margin):
    fusion = tile.radar_ok & tile.optical_ok
    radar = tile.radar_ok & ~fusion
    probability = np.full(tile.radar_ok.shape, np.nan, dtype=np.float32)
    mask = np.full(tile.radar_ok.shape, 255, dtype=np.uint8)
    quality = np.full(tile.radar_ok.shape, 255, dtype=np.uint8)
    for model_name, pixels in (("fusion", fusion), ("radar", radar)):
        if not pixels.any():
            continue
        threshold = bundle["thresholds"][model_name]
        values = bundle["models"][model_name].predict_proba(vectors(tile, model_name, pixels))[:, 1]
        probability[pixels] = values
        mask[pixels] = values >= threshold
        quality[pixels] = (2 * (np.abs(values - threshold) <= margin)).astype(np.uint8)
    quality[radar] |= 1
    quality[radar & tile.cloud] |= 4
    quality[radar & ~tile.cloud] |= 8
    return mask, probability, quality
