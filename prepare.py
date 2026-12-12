"""Download and compact the official Sen1Floods11 paired chip splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import threading

import numpy as np
import requests
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCE = "https://storage.googleapis.com/sen1floods11/v1.1/"
LAYERS = "data/flood_events/HandLabeled"
SPLITS = ("train", "valid", "test", "bolivia")
# Rasterio uses one-based band indices. B10 is used only as an evaluation proxy.
OPTICAL = (4, 3, 2, 8, 12, 11)  # B04, B03, B02, B08, B11, B10
LOCAL = threading.local()


def fetch(path):
    if not hasattr(LOCAL, "session"):
        session = requests.Session()
        retries = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retries))
        LOCAL.session = session
    response = LOCAL.session.get(f"{SOURCE}{path}", timeout=(8, 70))
    response.raise_for_status()
    return response.content


def load_index():
    index = []
    seen = set()
    for split in SPLITS:
        content = fetch(f"splits/flood_handlabeled/flood_{split}_data.csv").decode("utf-8-sig")
        for radar, target in csv.reader(content.splitlines()):
            chip = radar.removesuffix("_S1Hand.tif")
            event = chip.split("_", 1)[0]
            if target != f"{chip}_LabelHand.tif" or chip in seen or (event == "Bolivia") != (split == "bolivia"):
                raise ValueError(f"Inconsistent official split or pairing for {chip}.")
            seen.add(chip)
            index.append((split, chip, event))
    return index


def read_layer(chip, layer, bands, side):
    with MemoryFile(fetch(f"{LAYERS}/{layer}/{chip}_{layer}.tif")) as memory, memory.open() as raster:
        if raster.crs is None:
            raise ValueError(f"Missing CRS for {chip} {layer}.")
        if side > min(raster.height, raster.width):
            raise ValueError(f"Output exceeds native chip dimensions for {chip}.")
        pixels = raster.read(bands, out_shape=(len(bands), side, side),
                             resampling=Resampling.nearest, masked=True)
        geometry = (raster.crs.to_string(), raster.transform, raster.width, raster.height)
        return pixels, geometry


def prepare_chip(record, output, side):
    split, chip, event = record
    target = output / f"{chip}.npz"
    if target.exists():
        return
    radar, radar_grid = read_layer(chip, "S1Hand", (1, 2), side)
    optical, optical_grid = read_layer(chip, "S2Hand", OPTICAL, side)
    label, grid = read_layer(chip, "LabelHand", (1,), side)
    for paired in (radar_grid, optical_grid):
        if (grid[0] != paired[0] or grid[2:] != paired[2:] or
                not grid[1].almost_equals(paired[1], precision=1e-8)):
            raise ValueError(f"Input grids are misaligned for {chip}.")
    label = label[0].filled(-1)
    if not np.isin(label, [-1, 0, 1]).all():
        raise ValueError(f"Unexpected label values for {chip}.")
    radar = radar.astype(np.float32).filled(np.nan)
    optical = optical.astype(np.float32).filled(np.nan)
    valid_radar = np.isfinite(radar).all(axis=0) & (radar > -100).all(axis=0)
    valid_optical = np.isfinite(optical).all(axis=0) & (optical[:5] > 0).any(axis=0)
    label[~(valid_radar & valid_optical)] = -1
    # Keep integer reflectance and quantize SAR to centidecibels for compact storage.
    radar = np.rint(np.nan_to_num(radar, nan=-99, posinf=-99, neginf=-99).clip(-99, 50) * 100).astype(np.int16)
    optical = np.nan_to_num(optical, nan=0, posinf=0, neginf=0).clip(0, 65535).astype(np.uint16)
    crs, transform, width, height = grid
    transform = transform * transform.scale(width / side, height / side)
    temporary = target.with_suffix(".partial.npz")
    np.savez_compressed(temporary, radar=radar, optical=optical, labels=label.astype(np.int8),
                        split=split, event=event, crs=crs, transform=np.array(transform[:6]))
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sen1floods11-128"))
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.side < 32 or args.side > 512 or args.side % 4 or args.workers < 1:
        parser.error("Use a chip side between 32 and 512 divisible by four, and at least one worker.")
    args.data.mkdir(parents=True, exist_ok=True)
    index = load_index()
    spec = {"origin": SOURCE, "side": args.side, "splits": SPLITS}
    settings = args.data / "dataset.json"
    if settings.exists() and json.loads(settings.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError(f"{args.data} uses different preparation settings.")
    settings.write_text(json.dumps(spec, indent=2) + "\n")
    (args.data / "events.geojson").write_bytes(fetch("Sen1Floods11_Metadata.geojson"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(prepare_chip, item, args.data, args.side): item for item in index}
        errors = []
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as error:
                record = jobs[job]
                errors.append(record[1])
                print(f"Failed {record[1]}: {error}", flush=True)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} chips processed · {len(errors)} failed", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} chip downloads failed. Rerun to reuse the completed files.")
    manifest = args.data / "manifest.json"
    manifest.write_text(json.dumps({"dataset": spec, "chips": index}, indent=2) + "\n")


if __name__ == "__main__":
    main()
