# Surface-water mapping during floods

Can combining Sentinel-1 radar with Sentinel-2 optical imagery improve a water map on a flood event the model has never seen? This project benchmarks that question on the public Sen1Floods11 hand-labeled dataset.

## First benchmark

All **446 hand-labeled chips** were processed. The table reports water IoU. A higher value indicates better water-pixel overlap.

| Method | Regular test (90 chips) | Bolivia holdout (15 chips) |
| --- | ---: | ---: |
| Radar VH threshold | 0.523 | 0.501 |
| Optical MNDWI | 0.791 | 0.748 |
| Radar U-Net | 0.532 | 0.622 |
| Optical U-Net | 0.758 | 0.751 |
| Fusion U-Net | 0.764 | 0.753 |

On Bolivia, fusion scored **0.753 IoU**, close to the optical U-Net at **0.751** and the optical index at **0.748**. The simple optical index led the regular test split with **0.791 IoU**. This single-event pilot provides little evidence for a consistent fusion advantage.

![Real Sentinel-2 and Sentinel-1 data, hand labels, and three model outputs from the Bolivia holdout](example/bolivia-example.png)

The example uses paired Sentinel-1 and Sentinel-2 observations from **15 February 2018**. Contains modified Copernicus Sentinel data 2018. The example chip was selected by median water share among Bolivia chips with labeled water. [Metrics](example/metrics.csv) · [Run configuration](example/run.json)

## Evaluation design

- **Split.** The official 252 training, 89 validation, and 90 test chips are used as published. All 15 Bolivia chips are held out as an unseen event. The ordinary test split mixes events also represented in training.
- **Comparable inputs.** Three U-Nets share the same small architecture, loss, training budget, and resolution. Inputs are Sentinel-1 VV/VH, Sentinel-2 RGB/NIR/SWIR, or both. Two simple baselines use VH backscatter and the optical Modified Normalized Difference Water Index (MNDWI).
- **Model selection.** Epochs, thresholds, and the high-cirrus proxy cutoff use the validation split. Each method is evaluated on the same pixels where both sensors and the hand label are valid.
- **Spatial resolution.** This first run downsamples 512 × 512 chips to 128 × 128 using nearest-neighbour sampling. The example GeoTIFFs retain the benchmark grid and CRS.
- **Metric.** Pooled water IoU measures the overlap between predicted and labeled water pixels. Precision measures how many detected water pixels were labeled water. Recall measures how much labeled water the model detected.

## Reproduce the benchmark

The commands below use Python 3.10 or later with CPU PyTorch on Linux. The data preparer downloads and compacts the raster triplets into a resumable local cache.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare.py
python benchmark.py
```

Runs produce per-split metrics, model weights, an example figure, and three georeferenced prediction masks. In the GeoTIFFs, 0 means non-water, 1 means water, and 255 means excluded by the common validity mask.

## Interpretation

The hand masks label **surface water during flood events**. Flood-only mapping would need a pre-event reference or a validated permanent-water mask. The B10 cirrus-band subset is an exploratory reflectance proxy. It can indicate possible cirrus contamination, and the benchmark imagery has no supplied optical cloud mask. Sensor acquisitions can also be separated in time. The 15-chip Bolivia result is a single unseen-event test. Its high-cirrus subset had zero eligible pixels, so that subset has no reported score.

## Data and citation

[Sen1Floods11 dataset and label documentation](https://github.com/cloudtostreet/Sen1Floods11). Bonafilia, Tellman, Anderson and Issenberg (2020), [Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html).
