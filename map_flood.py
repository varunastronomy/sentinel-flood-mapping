"""Map a new aligned flood scene in native-grid GeoTIFFs and report coverage."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import rasterio
from threadpoolctl import threadpool_limits

from flood_scene import OPTICAL_BANDS, SCHEMA, Scene, routed

OUTPUTS = {
    "flood": ("uint8", 255, "0 non-flood, 1 predicted flood, 255 unobserved"),
    "score": ("float32", -1, "Raw score from the selected model; -1 unobserved"),
    "quality": ("uint8", 255, "Bit 1 SAR fallback; bit 2 near threshold; bit 4 cloud or shadow; "
                              "bit 8 optical unavailable; 255 unobserved"),
}


def run(model, pre, post, out, *, optical=None, cloud=None, radar_units="linear",
        optical_bands=OPTICAL_BANDS, optical_scale=.0001, margin=.10, window=512, threads=4):
    start = time.perf_counter()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    # joblib bundles must come from a trusted fit of this repository.
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    bundle = joblib.load(model)
    if bundle.get("schema") != SCHEMA:
        raise ValueError("Model and scene feature schemas differ.")
    out.parent.mkdir(parents=True, exist_ok=True)

    counts = dict(total_pixels=0, predicted_pixels=0, predicted_flood_pixels=0, radar_fallback_pixels=0,
                  cloud_or_shadow_pixels=0, optical_unavailable_pixels=0, near_threshold_pixels=0)
    with TemporaryDirectory(prefix=".flood-map-", dir=out.parent) as work:
        staged = Path(work) / "map"
        staged.mkdir()
        with Scene(pre, post, optical, cloud, radar_units=radar_units, optical_bands=optical_bands,
                   optical_scale=optical_scale) as scene, ExitStack() as stack, threadpool_limits(limits=threads):
            grid = scene.grid
            transform = grid.transform
            factor = grid.crs.linear_units_factor[1]
            if not np.allclose([abs(transform.a) * factor, abs(transform.e) * factor,
                                transform.b, transform.d], [10, 10, 0, 0]):
                raise ValueError("Expected an aligned north-up radar raster on a 10 m projected grid.")
            profile = dict(driver="GTiff", width=grid.width, height=grid.height, count=1, crs=grid.crs,
                           transform=transform, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
            outputs = {}
            for name, (dtype, nodata, description) in OUTPUTS.items():
                raster = stack.enter_context(rasterio.open(staged / f"{name}.tif", "w", **profile,
                                                           dtype=dtype, nodata=nodata))
                raster.set_band_description(1, description)
                raster.update_tags(FEATURE_SCHEMA=SCHEMA, MODELS_SHA256=model_hash)
                outputs[name] = raster
            report = {
                "feature_schema": SCHEMA, "model_sha256": model_hash,
                "crs": str(grid.crs), "shape": [grid.height, grid.width], "resolution_metres": 10,
                "pre_radar": str(pre), "post_radar": str(post), "pre_optical": str(optical) if optical else None,
                "cloud_mask": str(cloud) if cloud else None, "uncertain_score_margin": margin,
                "thresholds": {mode: bundle["thresholds"][mode] for mode in ("radar", "fusion")},
            }
            for box in scene.windows(window):
                tile = scene.read(box)
                flood, scores, quality = routed(tile, bundle, margin)
                outputs["flood"].write(flood, 1, window=box)
                outputs["score"].write(np.nan_to_num(scores, nan=-1), 1, window=box)
                outputs["quality"].write(quality, 1, window=box)
                present = quality != 255
                counts["total_pixels"] += len(present.ravel())
                counts["predicted_pixels"] += int(present.sum())
                counts["predicted_flood_pixels"] += int(np.count_nonzero(flood == 1))
                counts["radar_fallback_pixels"] += int(np.count_nonzero(present & ((quality & 1) != 0)))
                counts["near_threshold_pixels"] += int(np.count_nonzero(present & ((quality & 2) != 0)))
                counts["cloud_or_shadow_pixels"] += int(np.count_nonzero(present & ((quality & 4) != 0)))
                counts["optical_unavailable_pixels"] += int(np.count_nonzero(present & ((quality & 8) != 0)))
        report.update(counts)
        report["fusion_pixels"] = counts["predicted_pixels"] - counts["radar_fallback_pixels"]
        report["coverage"] = counts["predicted_pixels"] / counts["total_pixels"]
        report["runtime_seconds"] = time.perf_counter() - start
        (staged / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pre-radar", type=Path, required=True)
    parser.add_argument("--post-radar", type=Path, required=True)
    parser.add_argument("--pre-optical", type=Path)
    parser.add_argument("--cloud-mask", type=Path)
    parser.add_argument("--radar-units", choices=["linear", "db"], default="linear")
    parser.add_argument("--optical-bands", type=int, nargs=4, default=OPTICAL_BANDS,
                        metavar=("GREEN", "RED", "NIR", "SWIR"))
    parser.add_argument("--optical-scale", type=float, default=.0001)
    parser.add_argument("--margin", type=float, default=.10)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.window, args.threads, *args.optical_bands) < 1 or not 0 <= args.margin <= 1
            or not np.isfinite(args.optical_scale) or args.optical_scale <= 0
            or len(set(args.optical_bands)) != 4):
        parser.error("Check score margin, positive window and threads, and distinct optical bands.")
    try:
        report = run(args.model, args.pre_radar, args.post_radar, args.out, optical=args.pre_optical,
                     cloud=args.cloud_mask, radar_units=args.radar_units,
                     optical_bands=args.optical_bands, optical_scale=args.optical_scale,
                     margin=args.margin, window=args.window, threads=args.threads)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"Flood mapping failed: {error}\n")
    print(f"Coverage {report['coverage']:.1%} · {report['predicted_flood_pixels']:,} predicted flood pixels · "
          f"{report['runtime_seconds']:.2f}s · {args.out}")


if __name__ == "__main__":
    main()
