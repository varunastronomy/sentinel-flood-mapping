"""Select a flood review operating point on validation and evaluate its trade-off."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_expanded import checked_manifest, radar_context, rasters, score_flat

CANDIDATES = ("prior_radar", "radar_terrain_context", "agreement")
GRID = np.round(np.r_[np.arange(.25, .96, .025), .97, .98, .99], 3)


def add_histogram(histogram, y, probability):
    at = np.searchsorted(GRID, probability, side="right")
    for cls in (0, 1):
        histogram[cls] += np.bincount(at[y == cls], minlength=len(GRID) + 1)


def predictions(hist):
    return hist[..., 1:][..., ::-1].cumsum(axis=-1)[..., ::-1]


def choose(events, target):
    choices = []
    for method in CANDIDATES:
        by_event = np.stack([values for (evt, name), values in events.items() if name == method])
        detected = predictions(by_event)
        reported = detected.sum(axis=1)
        fp, tp = detected.sum(axis=0)
        flood = by_event[:, 1].sum()
        for i, threshold in enumerate(GRID):
            alerts = int(tp[i] + fp[i])
            represented = int((reported[:, i] >= 10).sum())
            if alerts < 500 or represented < (len(by_event) + 1) // 2:
                continue
            precision, recall = tp[i] / alerts, tp[i] / flood
            result = {"method": method, "cutoff": float(threshold), "precision": float(precision),
                      "recall": float(recall), "alert_pixels": alerts, "events_with_at_least_ten_alerts": represented}
            choices.append(result)
    if not choices:
        raise ValueError("No validation operating point met the minimum alert support.")
    met = [c for c in choices if c["precision"] >= target]
    selected = max(met, key=lambda c: c["recall"]) if met else max(choices, key=lambda c: c["precision"])
    return {**selected, "target_precision": target, "target_met_on_validation": bool(met)}


def score_tile(record, base, expanded, models, names):
    radar, valid, dem, labels, _ = rasters(base, expanded, record)
    idx = np.flatnonzero(valid & (labels < 3))
    y = labels.ravel()[idx] == 2
    values = {}
    requested = set(names)
    if "agreement" in names:
        requested.update(CANDIDATES[:2])
    for method in requested.intersection(CANDIDATES[:2]):
        features = radar_context(radar, valid, dem) if method.endswith("context") else radar
        values[method] = score_flat(models[method], features, idx)
    if "agreement" in names:
        values["agreement"] = np.minimum(values[CANDIDATES[0]], values[CANDIDATES[1]])
    return y, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/geoid-10m"))
    parser.add_argument("--expanded", type=Path, default=Path("data/geoid-expanded"))
    parser.add_argument("--run", type=Path, default=Path("runs/expanded-flood"))
    parser.add_argument("--target", type=float, default=.80)
    args = parser.parse_args()
    if not .5 <= args.target <= 1.:
        parser.error("Target precision must be between 0.5 and 1.")
    records, _, digest = checked_manifest(args.expanded / "manifest.json")
    bundle = joblib.load(args.run / "models.joblib")
    if bundle["dataset_sha256"] != digest:
        raise ValueError("Model and evaluation manifest differ.")
    events = defaultdict(lambda: np.zeros((2, len(GRID) + 1), dtype=np.int64))
    test = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    with threadpool_limits(limits=4):
        for item in records:
            if item["split"] != "val":
                continue
            y, values = score_tile(item, args.base, args.expanded, bundle["models"], CANDIDATES)
            for method in CANDIDATES:
                add_histogram(events[item["event"], method], y, values[method])
        operating_point = choose(events, args.target)
        print("Validation choice", json.dumps(operating_point), flush=True)
        for item in records:
            if item["split"] != "test":
                continue
            method = operating_point["method"]
            y, values = score_tile(item, args.base, args.expanded, bundle["models"], (method,))
            positive = values[method] >= operating_point["cutoff"]
            test[item["event"]] += np.array([np.count_nonzero(y & positive), np.count_nonzero(~y & positive),
                                              int(y.sum()), len(y)], dtype=np.int64)
    def summarize(values):
        tp, fp, truth, eligible = map(int, values)
        return dict(precision=tp / (tp + fp) if tp + fp else None,
                    recall=tp / truth if truth else None,
                    alert_pixels=tp + fp, matched_flood_pixels=tp, reference_flood_pixels=truth,
                    eligible_pixels=eligible)
    report = {"purpose": "Secondary analyst-review operating point selected using validation only",
              "validation_selected": operating_point,
              "test": summarize(np.sum(list(test.values()), axis=0)),
              "per_event": {event:summarize(values) for event, values in test.items()}}
    (args.run / "alert_operating_point.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Fresh holdout", json.dumps(report["test"]), flush=True)


if __name__ == "__main__":
    main()
