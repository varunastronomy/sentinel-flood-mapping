"""Compare a radar and terrain segmentation model on a fresh event holdout."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import rasterio
import scipy.ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from benchmark_geoid import checked_manifest, counts, metrics
from flood_scene import Scene

MODELS = ("prior_radar", "expanded_radar", "radar_terrain_context")
GRID = np.round(np.arange(.10, .96, .05), 2)


def local_mean(values, valid, width):
    numerator = ndi.uniform_filter(np.where(valid, values, 0), size=width, mode="nearest")
    weight = ndi.uniform_filter(valid.astype(np.float32), size=width, mode="nearest")
    return np.divide(numerator, weight, out=np.full_like(numerator, np.nan), where=weight > 0)


def radar_context(radar, valid, dem):
    features = [*radar]
    for width in (7, 25):
        features.extend(local_mean(radar[i], valid, width) for i in (2, 3, 4, 5))
    mean = local_mean(radar[3], valid, 9)
    mean_square = local_mean(np.square(radar[3]), valid, 9)
    features.append(np.sqrt(np.maximum(mean_square - mean**2, 0)))
    features.extend(local_mean((radar[i] < -23).astype(np.float32), valid, 25) for i in (1, 3))
    for i in (4, 5):
        centre = np.median(radar[i][valid]) if valid.any() else 0
        features.append(radar[i] - centre)

    dem_valid = np.isfinite(dem)
    elevation = local_mean(dem, dem_valid, 3)
    dy, dx = np.gradient(elevation, 10.)
    slope = np.hypot(dy, dx)
    for width in (41, 101):
        low = ndi.minimum_filter(np.where(dem_valid, dem, np.inf), size=width, mode="nearest")
        high = ndi.maximum_filter(np.where(dem_valid, dem, -np.inf), size=width, mode="nearest")
        features.extend([np.where(dem_valid, dem - low, np.nan),
                         np.where(dem_valid, high - low, np.nan)])
    features.append(np.where(dem_valid, slope, np.nan))
    return np.stack(features)


def rasters(base, expanded, row):
    native_path = ((base if row["original"] else expanded) / "tiles" / row["tile"])
    dem_path = expanded / "tiles" / row["tile"] / "dem.tif"
    with Scene(native_path / "s1rtc_pre.tif", native_path / "s1rtc_post.tif",
               label=native_path / "label.tif") as scene, rasterio.open(dem_path) as elevation:
        grid = scene.grid
        transform = grid.transform
        if (grid.crs != elevation.crs or grid.shape != elevation.shape
                or not transform.almost_equals(elevation.transform, precision=1e-6)
                or not np.allclose([transform.a, transform.e, transform.b, transform.d], [10,-10,0,0])):
            raise ValueError(f"DEM grid mismatch for {row['tile']}")
        radar = scene.read(None)
        labels = scene.labels(None)
        dem = elevation.read(1, masked=True, out_dtype="float32").filled(np.nan)
        profile = grid.profile.copy()
    return radar.radar, radar.radar_ok, dem, labels, profile


def sample(eligible, reference, cap, radar, seed):
    positions = []
    for klass, limit in ((0, cap), (1, cap // 2), (2, cap)):
        idx = np.flatnonzero(eligible & (reference == klass))
        if len(idx) > limit:
            if klass == 0:
                difficult = idx[(radar[3].ravel()[idx] < -20) & (radar[5].ravel()[idx] < -1)]
                hard = seed.choice(difficult, min(len(difficult), limit // 2), replace=False)
                rest = np.setdiff1d(idx, hard, assume_unique=True)
                idx = np.r_[hard, seed.choice(rest, limit - len(hard), replace=False)]
            else:
                idx = seed.choice(idx, limit, replace=False)
        positions.extend(idx)
    return np.asarray(positions, dtype=np.int64)


def fit(records, base, expanded, cap, seed):
    rng = np.random.default_rng(seed)
    raw, context, truth = [], [], []
    for i, item in enumerate(records, 1):
        radar, valid, dem, labels, _ = rasters(base, expanded, item)
        idx = sample(valid & (labels < 3), labels, cap, radar, rng)
        extended = radar_context(radar, valid, dem)
        raw.append(radar.reshape(radar.shape[0], -1)[:, idx].T)
        context.append(extended.reshape(extended.shape[0], -1)[:, idx].T)
        truth.append(labels.ravel()[idx] == 2)
        if i % 12 == 0 or i == len(records):
            print(f"Training features · {i}/{len(records)} native tiles", flush=True)
    target = np.concatenate(truth)
    if len(np.unique(target)) != 2:
        raise ValueError("Training requires sampled flood and non-flood pixels.")
    models, sizes = {}, {}
    for name, data in (("expanded_radar", raw), ("radar_terrain_context", context)):
        X = np.concatenate(data)
        model = HistGradientBoostingClassifier(max_iter=56, max_leaf_nodes=25, learning_rate=.12,
                                               l2_regularization=1., early_stopping=False,
                                               random_state=seed)
        model.fit(X, target)
        models[name] = model
        sizes[name] = {"samples": len(target), "flood_samples": int(target.sum()), "features": X.shape[1]}
        print(f"Fitted {name} on {len(target):,} native pixels", flush=True)
    return models, sizes


def score_flat(model, data, idx, chunk_size=100_000):
    data = data.reshape(data.shape[0], -1)
    values = np.empty(len(idx), dtype=np.float32)
    for start in range(0, len(idx), chunk_size):
        stop = start + chunk_size
        values[start:stop] = model.predict_proba(data[:, idx[start:stop]].T)[:, 1]
    return values


def choose_thresholds(records, base, expanded, models):
    grouped = defaultdict(lambda: np.zeros((2, len(GRID) + 1), dtype=np.int64))
    for i, item in enumerate(records, 1):
        radar, valid, dem, labels, _ = rasters(base, expanded, item)
        idx = np.flatnonzero(valid & (labels < 3))
        if len(idx):
            y = labels.ravel()[idx] == 2
            extended = radar_context(radar, valid, dem)
            for name in MODELS[1:]:
                score = score_flat(models[name], extended if name.endswith("context") else radar, idx)
                bins = np.searchsorted(GRID, score, side="right")
                for cls in (0, 1):
                    grouped[item["event"], name][cls] += np.bincount(
                        bins[y == cls], minlength=len(GRID) + 1
                    )
        if i % 5 == 0 or i == len(records):
            print(f"Validation scored · {i}/{len(records)} native tiles", flush=True)

    selected, diagnostics = {}, {}
    for name in MODELS[1:]:
        by_event = []
        for (event, mode), hist in grouped.items():
            if mode != name or not hist[1].sum():
                continue
            fp, tp = hist[:, 1:][:, ::-1].cumsum(axis=1)[:, ::-1]
            by_event.append(tp / (hist[1].sum() + fp))
        if not by_event:
            raise ValueError("The validation events have no reference flood pixels.")
        macro = np.mean(by_event, axis=0)
        choice = np.argmax(macro)
        selected[name] = float(GRID[choice])
        diagnostics[name] = {"equal_event_iou": float(macro[choice]), "events": len(by_event)}
    return selected, diagnostics


def holdout(records, base, expanded, models, thresholds, out):
    groups = defaultdict(lambda: np.zeros(8, dtype=np.int64))
    countries = defaultdict(set)
    exports = out / "example-masks"
    exports.mkdir(exist_ok=True)
    for i, item in enumerate(records, 1):
        radar, valid, dem, labels, profile = rasters(base, expanded, item)
        reference = labels < 3
        idx = np.flatnonzero(valid & reference)
        extended = radar_context(radar, valid, dem)
        countries[item["event"]].update(item["countries"].split(", "))
        for name in MODELS:
            source = extended if name.endswith("context") else radar
            predicted = np.zeros(valid.shape, dtype=bool)
            predicted.flat[idx] = score_flat(models[name], source, idx) >= thresholds[name]
            evaluation = counts(labels, predicted, valid, reference)
            groups[item["event"], name] += evaluation
            groups["POOLED", name] += evaluation
            if i in (1, 13) and name == "radar_terrain_context":
                # The examples are fixed by manifest position, independent of model scores.
                usable = np.flatnonzero(valid)
                mask = np.full(valid.shape, 255, dtype=np.uint8)
                mask.flat[usable] = score_flat(models[name], source, usable) >= thresholds[name]
                with rasterio.open(exports / f"{item['tile']}.tif", "w", driver="GTiff",
                                   width=profile["width"], height=profile["height"], count=1,
                                   crs=profile["crs"], transform=profile["transform"], dtype="uint8",
                                   nodata=255, compress="deflate") as raster:
                    raster.write(mask, 1)
        print(f"Fresh holdout scored · {i}/{len(records)} · {item['tile']}", flush=True)
    return [{"event": evt, "countries": ", ".join(sorted(countries[evt])), "method": method,
             **metrics(stats)} for (evt, method), stats in groups.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("data/geoid-10m"))
    p.add_argument("--expanded", type=Path, default=Path("data/geoid-expanded"))
    p.add_argument("--prior", type=Path, default=Path("runs/flood-only/models.joblib"))
    p.add_argument("--out", type=Path, default=Path("runs/expanded-flood"))
    p.add_argument("--samples-per-tile", type=int, default=2600)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.samples_per_tile < 2 or args.threads < 1:
        p.error("Require at least two samples per tile and one thread.")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    records, events, digest = checked_manifest(args.expanded / "manifest.json")
    split = {name: [r for r in records if r["split"] == name] for name in events}
    previous = joblib.load(args.prior)
    with threadpool_limits(limits=args.threads):
        models, samples = fit(split["train"], args.base, args.expanded, args.samples_per_tile, args.seed)
        thresholds, validation = choose_thresholds(split["val"], args.base, args.expanded, models)
        models["prior_radar"] = previous["models"]["radar"]
        thresholds["prior_radar"] = previous["thresholds"]["radar"]
        bundle = {"schema": "geoid-rtc-terrain-context-v1", "models": models,
                  "thresholds": thresholds, "dataset_sha256": digest}
        joblib.dump(bundle, args.out / "models.joblib", compress=3)
        results = holdout(split["test"], args.base, args.expanded, models, thresholds, args.out)
    with (args.out / "event_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    equal_event = {}
    for method in MODELS:
        eligible = [r["flood_iou"] for r in results if r["method"] == method and r["event"] != "POOLED"
                    and r["flood_iou"] is not None]
        equal_event[method] = float(np.mean(eligible))
    info = {"manifest_sha256": digest, "prior_model_sha256": hashlib.sha256(args.prior.read_bytes()).hexdigest(),
            "seed": args.seed, "tiles": {name: len(rows) for name, rows in split.items()},
            "events": {name: sorted(values) for name, values in events.items()},
            "train_samples": samples, "thresholds": thresholds, "validation": validation,
            "equal_event_iou": equal_event, "runtime_seconds": time.perf_counter() - start}
    (args.out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    for method in MODELS:
        stats = next(row for row in results if row["event"] == "POOLED" and row["method"] == method)
        print(f"{method}: mean event IoU {equal_event[method]:.3f}, pooled {stats['flood_iou']:.3f}, "
              f"precision {stats['precision']:.3f}, recall {stats['recall']:.3f}", flush=True)


if __name__ == "__main__":
    main()
