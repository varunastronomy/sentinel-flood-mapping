"""Download a checksum-verified sample of disjoint GEOID-Flood event activations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import threading
import time

import numpy as np
import pandas as pd
import rasterio
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCE = "https://huggingface.co/datasets/links-ads/geoid-flood/resolve/v1.1/"
MAIN = "geoid-flood"
HELDOUT = "geoid-flood-heldout"
EVENTS = {
    ("train", MAIN): ("EMSR203", "EMSR184", "EMSR265", "EMSR772",
                      "EMSR838", "EMSR479", "EMSR199", "EMSR559"),
    ("val", MAIN): ("EMSR251", "EMSR639", "EMSR799"),
    ("test", MAIN): ("EMSR279", "EMSR470", "EMSR514", "EMSR438"),
    ("test", HELDOUT): ("EMSR857", "EMSR865", "EMSR870", "EMSR871"),
}
MEMBER_PATTERN = re.compile(r"^(EMSR\d+-\d+-\d+)_(s1rtc_(?:pre|post)|s2l2a_pre|cloudmask_pre|label|dem)(?:_\d+T\d+)?\.tif$")
LAYERS = ("s1rtc_pre", "s1rtc_post", "s2l2a_pre", "cloudmask_pre", "label")
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "session"):
        current = requests.Session()
        retry = Retry(total=3, backoff_factor=.8, status_forcelist=(429, 500, 502, 503, 504))
        current.mount("https://", HTTPAdapter(max_retries=retry))
        LOCAL.session = current
    return LOCAL.session


def catalog(path, target):
    if not target.exists():
        response = session().get(f"{SOURCE}{path}", timeout=(10, 100))
        response.raise_for_status()
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(response.content)
        temporary.replace(target)
    return target


def members_for(index, candidates, layers=LAYERS):
    index_map = {}
    for shard in index["shards"]:
        tree = shard["path"].split("/", 1)[0]
        for member, bounds in zip(shard["members"], shard["member_index"], strict=True):
            name = member.rsplit("/", 1)[-1]
            match = MEMBER_PATTERN.match(name)
            if match and match[2] in layers and (tree, match[1]) in candidates:
                key = tree, match[1], match[2]
                if key in index_map:
                    raise ValueError(f"Duplicate raster index {key}")
                index_map[key] = (shard["path"], *bounds)
    return index_map


def download(record, layer, index_map, cache):
    tree, tile = record["tree"], record["tile"]
    shard, offset, size, digest = index_map[tree, tile, layer]
    directory = cache / tile
    directory.mkdir(exist_ok=True)
    destination = directory / f"{layer}.tif"
    if (destination.exists() and destination.stat().st_size == size
            and hashlib.sha256(destination.read_bytes()).hexdigest() == digest):
        return size
    last = offset + size - 1
    for attempt in range(4):
        try:
            with session().get(f"{SOURCE}{shard}", headers={"Range": f"bytes={offset}-{last}",
                                                           "Accept-Encoding": "identity"},
                               stream=True, timeout=(10, 70)) as response:
                if (response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-{last}/")):
                    raise ValueError(f"Invalid range response {response.status_code} for {tile} {layer}")
                data = response.content
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {tile} {layer}")
            temporary = destination.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(destination)
            return size
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def agenda(main, heldout, seed, candidates_per_event):
    rng = np.random.default_rng(seed)
    result = []
    for (split, tree), events in EVENTS.items():
        data = main if tree == MAIN else heldout
        for event in events:
            rows = data[(data.event_id == event) & (data.split == split)
                        & data.is_valid & (data.invalid_pixel_frac < .45)].copy()
            rows["tile"] = rows.event_id + "-" + rows.tile_id + "-" + rows.bbox_id
            rows = rows.sort_values("tile")
            indices = rng.choice(len(rows), size=min(candidates_per_event, len(rows)), replace=False)
            for row in rows.iloc[indices].itertuples():
                result.append({"tile": row.tile, "event": event, "split": split, "tree": tree,
                               "countries": row.countries, "event_time": row.event_time,
                               "delineation_time_post": row.delineation_time_post})
    return result


def inspect(record, index_map, candidates):
    for layer in ("cloudmask_pre", "label"):
        download(record, layer, index_map, candidates)
    folder = candidates / record["tile"]
    with rasterio.open(folder / "label.tif") as labels, rasterio.open(folder / "cloudmask_pre.tif") as cloud:
        y, qa = labels.read(1), cloud.read(1)
    valid = y != 255
    if not np.isin(y, (0, 1, 2, 255)).all() or not valid.any():
        raise ValueError(f"Invalid label for {record['tile']}")
    return {**record, "flood_share": float((y[valid] == 2).mean()),
            "cloud_or_shadow_share": float(np.isin(qa[valid], (1, 2, 3)).mean())}


def select(records):
    groups = {}
    for record in records:
        groups.setdefault(record["event"], []).append(record)
    selected = []
    for event, candidates in groups.items():
        positive = max(candidates, key=lambda item: item["flood_share"])
        remaining = [item for item in candidates if item["tile"] != positive["tile"]]
        cloudy = max(remaining, key=lambda item: item["cloud_or_shadow_share"])
        selected.extend([positive, cloudy])
        print(f"{event} {positive['split']:5} · {positive['countries']} · two selected tiles", flush=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/geoid-10m"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=5)
    args = parser.parse_args()
    if min(args.workers, args.candidates - 1) < 1 or args.seed < 0:
        parser.error("Use at least one worker and two candidates per event.")
    args.out.mkdir(parents=True, exist_ok=True)
    catalog_dir = args.out / "catalog"
    catalog_dir.mkdir(exist_ok=True)
    candidate_dir = args.out / "candidate-masks"
    candidate_dir.mkdir(exist_ok=True)
    raster_dir = args.out / "tiles"
    raster_dir.mkdir(exist_ok=True)
    main = pd.read_parquet(catalog(f"{MAIN}/tile_catalog.parquet", catalog_dir / "main.parquet"))
    heldout = pd.read_parquet(catalog(f"{HELDOUT}/tile_catalog.parquet", catalog_dir / "heldout.parquet"))
    index_path = catalog("shard_index.json.gz", catalog_dir / "shard_index.json.gz")
    records = agenda(main, heldout, args.seed, args.candidates)
    with gzip.open(index_path, "rt") as handle:
        index_map = members_for(json.load(handle), {(item["tree"], item["tile"]) for item in records})
    if len(index_map) != len(records) * len(LAYERS):
        raise ValueError("Published file index has incomplete candidate coverage.")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        summaries = list(pool.map(lambda item: inspect(item, index_map, candidate_dir), records))
        selected = select(summaries)
        for record in selected:
            key = record["tile"]
            (raster_dir / key).mkdir(exist_ok=True)
            for layer in ("label", "cloudmask_pre"):
                (raster_dir / key / f"{layer}.tif").write_bytes((candidate_dir / key / f"{layer}.tif").read_bytes())
        jobs = [(record, layer) for record in selected for layer in LAYERS[:3]]
        total = 0
        for i, size in enumerate(pool.map(lambda item: download(*item, index_map, raster_dir), jobs), 1):
            total += size
            if i % 15 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} imagery rasters checked · {total / 1e6:.1f} MB", flush=True)

    report = {"source": SOURCE, "seed": args.seed, "candidates_per_event": args.candidates,
              "selection": "Within seeded candidates, one most flood-labeled tile and one remaining tile with greatest cloud/shadow share.",
              "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
              "candidate_summaries": summaries, "tiles": selected}
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
