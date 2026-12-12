# Expanded 10 m flood-mapping benchmark

The run used 103 native-resolution GEOID-Flood v1.1 tiles across 38 distinct activations. The splits contain 64 training tiles, 15 validation tiles and 24 test tiles. The eight new test events were frozen using catalog validity and a seed before inspecting their labels. The three models were scored on the same 21,292,259 eligible pixels with 99.5% coverage.

| Method | Equal-event IoU | Pooled IoU | Flood precision | Flood recall |
| --- | ---: | ---: | ---: | ---: |
| Previous radar | 0.309 | 0.343 | 64.2% | 42.4% |
| Expanded radar | 0.228 | 0.228 | 27.9% | 55.4% |
| Radar and terrain context | 0.327 | 0.357 | 54.6% | 50.8% |

The radar-and-terrain model beat the previous radar model on 3 of 8 comparable test events. Its mean paired event IoU change was +0.018. The equal-event mean gives one vote to each flood activation. Pooled IoU gives larger mapped floods more influence.

Training and model thresholds used separate activations. Test scores are conditional on valid radar pixels. Accuracy can vary by event and region. The small fresh holdout describes the selected benchmark and is insufficient for deployment certification.

![Flood IoU by test event](fresh-holdout-results.png)

## Analyst review cutoff

The cutoff was selected using the six validation events. The selected rule required both the prior radar and the terrain-context model to exceed a score of 0.45. Validation precision was 82.8%. On the held-out events, precision was **68.7%** and recall was **48.5%**, with 829,048 correctly flagged flood pixels. The test precision fell short of the 80% validation target. [Review-cutoff report](alert_operating_point.json)

[All metrics](event_metrics.csv) · [Run metadata](run.json) · [GEOID-Flood](https://huggingface.co/datasets/links-ads/geoid-flood)

## Reproduce locally

```bash
python prepare_expanded.py
python benchmark_expanded.py
python audit_flood_alerts.py
```
