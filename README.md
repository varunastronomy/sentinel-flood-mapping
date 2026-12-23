<!-- PORTFOLIO_VISUAL_START -->
<p align="center">
  <img src="assets/portfolio-header.gif" width="960" alt="Sentinel-1 Flood Mapping · Map flood extent at 10 m with terrain features and event holdouts.">
</p>
<!-- PORTFOLIO_VISUAL_END -->

<p align="center">
  <img src="assets/flood-mapping-cover.webp" width="100%" alt="Concept illustration of satellite radar mapping newly inundated land alongside a river">
  <br><sub>AI-generated cover illustration. <a href="#satellite-and-holdout-animations">View the real benchmark animations</a>.</sub>
</p>

# Flood Mapping at 10 m with Sentinel-1 and Terrain Data

A reproducible Earth observation project for identifying newly inundated land from paired Sentinel-1 scenes. The repository includes an aligned-scene mapping command, reference labels that distinguish floodwater from permanent water, and separate events for training, validation, and testing.

## Results on eight new holdout events

The expanded experiment used **103 native 10 m GEOID-Flood tiles from 38 activations**, with **21.3 million eligible test pixels** from eight activations excluded from training and model selection.

| Model | Equal-event flood IoU | Pooled flood IoU | Flood precision | Flood recall |
| --- | ---: | ---: | ---: | ---: |
| Previous radar | 0.309 | 0.343 | 64.2% | 42.4% |
| Expanded radar | 0.228 | 0.228 | 27.9% | 55.4% |
| Radar and terrain context | 0.327 | 0.357 | 54.6% | 50.8% |

The terrain-context model improved mean flood-mask overlap by 0.018 and won on three of eight events. An agreement cutoff selected on validation data achieved 68.7% precision and 48.5% recall on the test events. These results support benchmarking and analyst review. Performance varies widely with the event.

[Full expanded benchmark](example/expanded/RESULTS.md) · [Per-event scores](example/expanded/event_metrics.csv) · [Validation-only alert cutoff](example/expanded/alert_operating_point.json)

## Satellite and holdout animations

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/radar-to-flood-map.gif" width="100%" alt="Animated before and after Sentinel-1 radar panels, model flood mask, and comparison with reference flood labels for an Australian holdout tile"><br><strong>From radar to a flood map</strong></td>
    <td width="50%" align="center"><img src="assets/eight-event-benchmark.gif" width="100%" alt="Animated comparison of previous radar and radar plus terrain flood IoU on eight unseen events"><br><strong>Results across eight unseen events</strong></td>
  </tr>
</table>

The radar loop shows Australia tile `EMSR586-2-9`, observed on 10 July 2021 and 5 July 2022, with a fixed model prediction and the supplied 4 July 2022 flood reference. The benchmark loop shows measured results for all eight events, including those where terrain context reduced IoU. Images contain modified Copernicus Sentinel data 2021–2022. [GEOID-Flood source and licensing](https://huggingface.co/datasets/links-ads/geoid-flood) · [Cover generation prompts](assets/image-prompts.md)

## Native 10 m flood-only benchmark

The upgrade uses **GEOID-Flood v1.1**. It learns to identify newly inundated land from paired Sentinel-1 RTC scenes. The reference labels distinguish background, permanent water, and floodwater. The optional optical input is a **pre-event Sentinel-2 reference** with an independent cloud and shadow mask. This tests the value of pre-event optical context.

The sample includes **38 native 1024 × 1024 tiles from 19 flood activations**. Eight activations are used for training, three for threshold selection, and eight for testing, including four from the dataset's later holdout collection. The test set contains 14.58 million reference-labeled pixels. Within each activation, the downloader selects two tiles from five seeded, eligible candidates. One favors flood pixels and one favors cloud or shadow coverage. The results describe this deliberately selected sample.

| Method | Flood IoU on classified pixels | Equal-event mean IoU | Coverage |
| --- | ---: | ---: | ---: |
| Radar change rule | 0.487 | 0.237 | 97.7% |
| Learned radar | 0.541 | 0.262 | 97.7% |
| Fusion with radar fallback | 0.549 | 0.262 | 97.7% |

On the same clear-reference pixels, the pre-event optical control scored 0.126 pooled IoU, radar scored 0.569, and fusion scored 0.579. On pixels marked as cloud or shadow in the optical reference, radar fallback covered 99.6% of the labeled area and reached 0.365 IoU. Across the four later events, radar alone reached 0.680 pooled IoU and the routed model reached 0.633. These results show the importance of evaluating by event and retaining a radar-only baseline.

![Flood IoU for the eight held-out activations](example/flood-only/event-iou.png)

![Native 10 m SAR input, reference labels, model predictions, and quality layers](example/flood-only/native-flood-examples.png)

[Event metrics](example/flood-only/event_metrics.csv) · [Tile metrics](example/flood-only/tile_metrics.csv) · [Selection manifest](example/flood-only/selection.json) · [Run details](example/flood-only/run.json)

The Guyana example verified optical-to-radar fallback on 696,144 cloud or shadow pixels. The second example verified radar-only operation when optical imagery is absent. Both output masks reproduced the corresponding benchmark confusion counts and preserved their native projection and grid. [Guyana quality report](example/flood-only/guyana-demo-quality.json) · [Radar-only quality report](example/flood-only/mozambique-radar-demo-quality.json)

### Reproduce the 10 m benchmark

Install the repository requirements before running the commands. Preparation downloads only selected, checksum-verified GeoTIFFs and caches them for retries. The reported run transferred about 718 MB of imagery.

```bash
python prepare_geoid.py
python benchmark_geoid.py
python -m unittest discover -s tests -v
```

### Map a new scene

Supply co-registered, north-up 10 m GeoTIFFs with a projected CRS. Pre- and post-event Sentinel-1 inputs must contain terrain-corrected VV and VH in bands 1 and 2. Radar defaults to linear backscatter. Use `--radar-units db` for calibrated decibel rasters. With optical input, supply the pre-event green, red, NIR, and SWIR1 bands plus a cloud mask coded 0 clear, 1 thick cloud, 2 thin cloud, and 3 shadow. Adjust `--optical-bands` and `--optical-scale` for other aligned optical stacks. Dates and geocoding come from upstream scene preparation.

```bash
python map_flood.py --model runs/flood-only/models.joblib \
  --pre-radar data/geoid-10m/tiles/EMSR514-1-21/s1rtc_pre.tif \
  --post-radar data/geoid-10m/tiles/EMSR514-1-21/s1rtc_post.tif \
  --pre-optical data/geoid-10m/tiles/EMSR514-1-21/s2l2a_pre.tif \
  --cloud-mask data/geoid-10m/tiles/EMSR514-1-21/cloudmask_pre.tif \
  --out runs/my-flood-map
```

Omit both optical arguments for radar-only operation. Load a trusted model bundle from your own benchmark run. The command writes `flood.tif` with values 0, 1, and 255 for non-flood, predicted flood, and unobserved. The accompanying `score.tif` contains uncalibrated classifier scores. The `quality.tif` flags radar fallback, scores near the threshold, and cloud or missing optical data. The `quality.json` report records coverage and runtime. The flags support analyst review. The large event-to-event variations still limit operational use.

[GEOID-Flood dataset and labels](https://huggingface.co/datasets/links-ads/geoid-flood) · [GEOID-Flood paper](https://arxiv.org/abs/2608.02315). Example imagery contains modified Copernicus Sentinel data, with imagery and reference layers distributed by GEOID-Flood under CC BY 4.0.

## Original surface-water benchmark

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
