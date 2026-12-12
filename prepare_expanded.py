"""Extend the original GEOID-Flood sample with a locked, fresh event holdout."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_geoid import MAIN, HELDOUT, catalog, download, members_for

LAYERS = ("s1rtc_pre", "s1rtc_post", "dem", "label")
ADDITIONAL = {
    ("train", MAIN): ("EMSR352", "EMSR332", "EMSR779", "EMSR774", "EMSR429", "EMSR326",
                      "EMSR424", "EMSR728", "EMSR756", "EMSR773", "EMSR692", "EMSR188",
                      "EMSR568", "EMSR165", "EMSR277", "EMSR258"),
    ("val", MAIN): ("EMSR706", "EMSR314", "EMSR333"),
    ("test", MAIN): ("EMSR586", "EMSR419", "EMSR275", "EMSR848"),
    ("test", HELDOUT): ("EMSR861", "EMSR866", "EMSR864", "EMSR868"),
}


def draw_catalog(main, heldout, seed):
    rng = np.random.default_rng(seed)
    records = []
    for (split, tree), events in ADDITIONAL.items():
        table = main if tree == MAIN else heldout
        for event in events:
            rows = table[(table.event_id == event) & (table.split == split)
                         & table.is_valid & (table.invalid_pixel_frac <= .45)].copy()
            rows["tile"] = rows.event_id + "-" + rows.tile_id + "-" + rows.bbox_id
            rows = rows.sort_values("tile")
            if len(rows) < 3:
                raise ValueError(f"{event} has fewer than three eligible tiles.")
            for row in rows.iloc[rng.choice(len(rows), size=3, replace=False)].itertuples():
                records.append({"tile": row.tile, "event": event, "split": split,
                                "tree": tree, "countries": row.countries,
                                "event_time": row.event_time, "delineation_time_post": row.delineation_time_post,
                                "original": False})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/geoid-10m"))
    parser.add_argument("--out", type=Path, default=Path("data/geoid-expanded"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("Use at least one worker and a nonnegative seed.")
    args.out.mkdir(parents=True, exist_ok=True)
    raster_dir = args.out / "tiles"
    raster_dir.mkdir(exist_ok=True)
    catalogs = args.base / "catalog"
    main = pd.read_parquet(catalog(f"{MAIN}/tile_catalog.parquet", catalogs / "main.parquet"))
    heldout = pd.read_parquet(catalog(f"{HELDOUT}/tile_catalog.parquet", catalogs / "heldout.parquet"))
    index_path = catalog("shard_index.json.gz", catalogs / "shard_index.json.gz")
    original = [{**r, "original": True} for r in json.loads((args.base / "manifest.json").read_text())["tiles"]
                if r["split"] != "test"]
    additions = draw_catalog(main, heldout, args.seed)
    records = original + additions
    owners = {}
    for item in records:
        previous = owners.setdefault(item["event"], item["split"])
        if previous != item["split"]:
            raise ValueError(f"Event leakage detected for {item['event']}")
    old_test = {r["event"] for r in json.loads((args.base / "manifest.json").read_text())["tiles"] if r["split"] == "test"}
    if old_test & set(owners):
        raise ValueError("The expanded run must exclude the original test events.")
    with gzip.open(index_path, "rt") as handle:
        index = members_for(json.load(handle), {(r["tree"], r["tile"]) for r in records}, LAYERS)
    if len(index) != len(records) * len(LAYERS):
        raise ValueError("Published file index does not cover the selected tiles.")
    plan = {"source_version": "GEOID-Flood v1.1", "sample_seed": args.seed,
            "selection": "Three seeded random catalog-valid tiles per additional event, selected before looking at label contents.",
            "original_test_excluded": sorted(old_test),
            "published_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(), "tiles": records}
    (args.out / "selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    required = [(r, layer) for r in records for layer in (("dem",) if r["original"] else LAYERS)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(download, record, layer, index, raster_dir) for record, layer in required]
        size = 0
        for i, job in enumerate(as_completed(jobs), 1):
            size += job.result()
            if i % 35 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} native rasters verified · {size / 1e6:.1f} MB", flush=True)
    temp = args.out / "manifest.partial.json"
    temp.write_text(json.dumps(plan, indent=2) + "\n")
    temp.replace(args.out / "manifest.json")


if __name__ == "__main__":
    main()
