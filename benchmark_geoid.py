"""Train native-resolution flood baselines and score disjoint event holdouts."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from flood_scene import MODES, SCHEMA, Scene, scores, vectors

THRESHOLDS = np.arange(10, 91, 5) / 100
CHANGE_RULES = [(wet, drop) for wet in (-25, -22, -19, -16) for drop in (0, 2, 4, 6)]
COLUMNS = ("tp", "fp", "fn", "tn", "eligible", "reference_valid", "permanent_flagged", "permanent_eligible")


def checked_manifest(path):
    payload = path.read_bytes()
    records = json.loads(payload)["tiles"]
    events, tiles = defaultdict(set), set()
    for row in records:
        tile, event, split = row["tile"], row["event"], row["split"]
        if (not re.fullmatch(r"EMSR\d+-\d+-\d+", tile) or tile in tiles
                or tile.split("-")[0] != event or split not in ("train", "val", "test")):
            raise ValueError("Invalid or duplicate tile in the manifest.")
        if row["tree"] == "geoid-flood-heldout" and split != "test":
            raise ValueError("The external holdout can only be used for testing.")
        tiles.add(tile)
        events[split].add(event)
    if any(not events[split] for split in ("train", "val", "test")):
        raise ValueError("Train, validation and test must each contain events.")
    if sum(map(len, events.values())) != len(set.union(*events.values())):
        raise ValueError("An activation is present in more than one split.")
    return records, dict(events), hashlib.sha256(payload).hexdigest()


def available(tile, mode):
    if mode == "radar":
        return tile.radar_ok
    if mode == "optical_reference":
        return tile.optical_ok
    return tile.radar_ok & tile.optical_ok


def collect_training(records, tiles, side, cap, seed):
    rng = np.random.default_rng(seed)
    inputs, truth = defaultdict(list), defaultdict(list)
    for item in records:
        with Scene.geoid(tiles / item["tile"]) as scene:
            for window in scene.windows(side):
                tile, target = scene.read(window), scene.labels(window)
                for mode in MODES:
                    valid = (target != 255) & available(tile, mode)
                    for klass in (0, 1, 2):
                        rows = np.flatnonzero(valid & (target == klass))
                        if len(rows) > cap:
                            rows = rng.choice(rows, size=cap, replace=False)
                        if not len(rows):
                            continue
                        chosen = np.zeros(valid.shape, dtype=bool)
                        chosen.flat[rows] = True
                        inputs[mode].append(vectors(tile, mode, chosen))
                        truth[mode].append(np.full(len(rows), klass == 2, dtype=np.uint8))
        print(f"Training sample · {item['tile']}", flush=True)
    data = {mode: (np.concatenate(inputs[mode]), np.concatenate(truth[mode])) for mode in MODES}
    if any(len(np.unique(y)) != 2 for _, y in data.values()):
        raise ValueError("Each training mode needs both flood and non-flood labels.")
    return data


def change_rule(tile, parameters):
    wet, drop = parameters
    return (tile.radar[3] <= wet) & (-tile.radar[5] >= drop)


def add_histogram(histogram, target, score):
    cut = np.searchsorted(THRESHOLDS, score, side="right")
    histogram[0] += np.bincount(cut[target != 2], minlength=len(THRESHOLDS) + 1)
    histogram[1] += np.bincount(cut[target == 2], minlength=len(THRESHOLDS) + 1)


def validation(records, tiles, models, side):
    histograms = {mode: np.zeros((2, len(THRESHOLDS) + 1), dtype=np.int64) for mode in MODES}
    rule_counts = np.zeros((len(CHANGE_RULES), len(COLUMNS)), dtype=np.int64)
    for item in records:
        with Scene.geoid(tiles / item["tile"]) as scene:
            for window in scene.windows(side):
                tile, target = scene.read(window), scene.labels(window)
                for mode in MODES:
                    valid = (target != 255) & available(tile, mode)
                    if valid.any():
                        probabilities = models[mode].predict_proba(vectors(tile, mode, valid))[:, 1]
                        add_histogram(histograms[mode], target[valid], probabilities)
                for i, rule in enumerate(CHANGE_RULES):
                    rule_counts[i] += counts(target, change_rule(tile, rule), tile.radar_ok, target != 255)
        print(f"Validation complete · {item['tile']}", flush=True)

    chosen, diagnostics = {}, {}
    for mode, histogram in histograms.items():
        if min(histogram.sum(axis=1)) == 0:
            raise ValueError(f"Validation split does not cover both classes for {mode}.")
        negatives, positives = histogram[:, 1:][:, ::-1].cumsum(axis=1)[:, ::-1]
        iou = positives / (histogram[1].sum() + negatives)
        index = int(np.argmax(iou))
        chosen[mode] = float(THRESHOLDS[index])
        diagnostics[mode] = float(iou[index])
    rule_ious = [metrics(rule)["flood_iou"] for rule in rule_counts]
    winning_rule = int(np.argmax(rule_ious))
    diagnostics["radar_change"] = rule_ious[winning_rule]
    return chosen, CHANGE_RULES[winning_rule], diagnostics


def counts(target, prediction, available_pixels, stratum):
    eligible = available_pixels & stratum
    found = prediction[eligible].astype(bool)
    selected = target[eligible]
    flood = selected == 2
    permanent = selected == 1
    return np.array([
        np.count_nonzero(found & flood), np.count_nonzero(found & ~flood),
        np.count_nonzero(~found & flood), np.count_nonzero(~found & ~flood),
        len(selected), np.count_nonzero(stratum),
        np.count_nonzero(found & permanent), np.count_nonzero(permanent),
    ], dtype=np.int64)


def metrics(values):
    values = [int(item) for item in values]
    tp, fp, fn, tn, eligible, area, perm_fp, perm_total = values
    return dict(
        flood_iou=tp / (tp + fp + fn) if tp + fp + fn else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        coverage=eligible / area if area else None,
        permanent_false_positive_fraction=perm_fp / perm_total if perm_total else None,
        **dict(zip(COLUMNS, values)),
    )


def test(records, tiles, bundle, side):
    aggregated = defaultdict(lambda: np.zeros(len(COLUMNS), dtype=np.int64))
    individual = []
    countries = defaultdict(set)
    for item in records:
        countries[item["event"]].update(item["countries"].split(", "))
        totals = defaultdict(lambda: np.zeros(len(COLUMNS), dtype=np.int64))
        with Scene.geoid(tiles / item["tile"]) as scene:
            grid = scene.grid.transform
            if not np.allclose([abs(grid.a), abs(grid.e), grid.b, grid.d], [10, 10, 0, 0]):
                raise ValueError(f"Expected a native 10 m grid for {item['tile']}")
            for window in scene.windows(side):
                tile, target = scene.read(window), scene.labels(window)
                labeled = target != 255
                masks = {mode: available(tile, mode) & labeled for mode in MODES}
                probabilities = {mode: scores(tile, bundle["models"][mode], mode, masks[mode])
                                 for mode in MODES}
                outputs = {mode: (probabilities[mode] >= bundle["thresholds"][mode], masks[mode])
                           for mode in MODES}
                radar_decision, radar_coverage = outputs["radar"]
                fusion_decision, fusion_coverage = outputs["fusion"]
                outputs["routed"] = (np.where(fusion_coverage, fusion_decision, radar_decision), radar_coverage)
                outputs["radar_change"] = (change_rule(tile, bundle["change_rule"]), radar_coverage)
                strata = {"all": labeled, "clear_reference": labeled & tile.optical_ok & tile.radar_ok,
                          "cloud_or_shadow": labeled & tile.cloud}
                for method, (prediction, predicted_pixels) in outputs.items():
                    for name, stratum in strata.items():
                        totals[name, method] += counts(target, prediction, predicted_pixels, stratum)
        for pair, value in totals.items():
            name, mode = pair
            aggregated[item["event"], name, mode] += value
            aggregated["POOLED", name, mode] += value
            aggregated["POOLED_LATER" if item["tree"] == "geoid-flood-heldout" else "POOLED_MAIN", name, mode] += value
            individual.append({"tile": item["tile"], "event": item["event"], "stratum": name,
                               "method": mode, **metrics(value)})
        print(f"Test complete · {item['tile']}", flush=True)
    complete = [{"event": event, "countries": ", ".join(sorted(countries[event])), "stratum": stratum, "method": method,
                 **metrics(values)}
                for (event, stratum, method), values in aggregated.items()]
    return complete, individual


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/geoid-10m"))
    parser.add_argument("--out", type=Path, default=Path("runs/flood-only"))
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--samples-per-class-window", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.window, args.samples_per_class_window, args.threads) < 1:
        parser.error("Window, sample limit and thread count must be positive.")
    start = time.perf_counter()
    records, events, manifest_hash = checked_manifest(args.data / "manifest.json")
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = {split: [row for row in records if row["split"] == split] for split in events}
    tiles = args.data / "tiles"
    train = collect_training(inputs["train"], tiles, args.window, args.samples_per_class_window, args.seed)
    models = {}
    with threadpool_limits(limits=args.threads):
        for mode, (X, y) in train.items():
            model = HistGradientBoostingClassifier(max_iter=36, max_leaf_nodes=15,
                                                   learning_rate=.13, l2_regularization=1.,
                                                   early_stopping=False, random_state=args.seed)
            model.fit(X, y)
            models[mode] = model
            print(f"Fitted {mode} on {len(y):,} native pixels", flush=True)
        thresholds, rule, validation_scores = validation(inputs["val"], tiles, models, args.window)
        bundle = {"schema": SCHEMA, "models": models, "thresholds": thresholds, "change_rule": rule,
                  "validation_iou": validation_scores, "manifest_sha256": manifest_hash,
                  "sklearn": sklearn.__version__}
        staging = args.out / "models.partial"
        joblib.dump(bundle, staging, compress=3)
        staging.replace(args.out / "models.joblib")
        summary, per_tile = test(inputs["test"], tiles, bundle, args.window)

    save_csv(args.out / "event_metrics.csv", summary)
    save_csv(args.out / "tile_metrics.csv", per_tile)
    report = {
        "label": "GEOID-Flood v1.1 class 2; permanent water is class 1, out-of-map is 255",
        "resolution_metres": 10, "tile_counts": {split: len(values) for split, values in inputs.items()},
        "events_by_split": {split: sorted(values) for split, values in events.items()},
        "train_pixels_by_mode": {mode: int(len(values[1])) for mode, values in train.items()},
        "thresholds": thresholds, "radar_change_rule": rule, "validation_iou": validation_scores,
        "seed": args.seed, "manifest_sha256": manifest_hash, "sklearn": sklearn.__version__,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
