"""Compare classical water thresholds and matched U-Nets on paired imagery."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MODES = {
    "Radar U-Net": [0, 1],
    "Optical U-Net": [2, 3, 4, 5, 6],
    "Fusion U-Net": [0, 1, 2, 3, 4, 5, 6],
}
EVALUATION = ("valid", "test", "bolivia")
PROB_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.entry = ConvBlock(channels, 8)
        self.down = ConvBlock(8, 16)
        self.core = ConvBlock(16, 24)
        self.up = ConvBlock(40, 16)
        self.finish = ConvBlock(24, 8)
        self.output = nn.Conv2d(8, 1, 1)
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, image):
        high = self.entry(image)
        low = self.down(self.pool(high))
        core = self.core(self.pool(low))
        low = self.up(torch.cat([self.upsample(core), low], dim=1))
        high = self.finish(torch.cat([self.upsample(low), high], dim=1))
        return self.output(high)[:, 0]


def normalize(radar, optics):
    """Translate calibrated input arrays into fixed scales for all model variants."""
    db = radar.astype(np.float32) / 100
    low = np.array([-32, -38], dtype=np.float32)[None, :, None, None]
    high = np.array([3, -2], dtype=np.float32)[None, :, None, None]
    radar_values = np.clip((db - low) / (high - low), 0, 1)
    optical_values = np.clip(optics[:, :5].astype(np.float32) / 6000, 0, 1)
    return np.concatenate([radar_values, optical_values], axis=1)


def load_data(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    splits, chips, events = zip(*manifest["chips"])
    radar, optical, labels, transforms, crs = [], [], [], [], []
    for split, chip, event in manifest["chips"]:
        with np.load(folder / f"{chip}.npz", allow_pickle=False) as data:
            if str(data["split"]) != split or str(data["event"]) != event:
                raise ValueError(f"Invalid cached chip membership for {chip}.")
            radar.append(data["radar"])
            optical.append(data["optical"])
            labels.append(data["labels"])
            transforms.append(data["transform"])
            crs.append(str(data["crs"]))
    radar, optical = np.stack(radar), np.stack(optical)
    inputs = normalize(radar, optical)
    vh_score = -radar[:, 1].astype(np.float32) / 100
    green, swir = optical[:, 1].astype(np.float32), optical[:, 4].astype(np.float32)
    mndwi = (green - swir) / np.maximum(green + swir, 1)
    reflectance = optical[:, 5].astype(np.float32) / 10000
    return inputs, vh_score, mndwi, reflectance, np.stack(labels), np.array(splits), chips, events, transforms, crs


def counts(labels, scores, threshold, mask=None):
    valid = labels >= 0
    if mask is not None:
        valid &= mask
    expected = labels[valid] == 1
    predicted = scores[valid] >= threshold
    return (int(np.count_nonzero(expected & predicted)),
            int(np.count_nonzero(~expected & predicted)),
            int(np.count_nonzero(expected & ~predicted)),
            int(valid.sum()))


def ratios(statistics):
    true, false, missed, valid = statistics
    if valid == 0:
        return dict(water_iou=None, water_f1=None, precision=None, recall=None,
                    true_water_pixels=0, valid_pixels=0)
    return dict(water_iou=true / max(true + false + missed, 1),
                water_f1=2 * true / max(2 * true + false + missed, 1),
                precision=true / max(true + false, 1),
                recall=true / max(true + missed, 1),
                true_water_pixels=true + missed, valid_pixels=valid)


def best_threshold(labels, scores, thresholds):
    return max(thresholds, key=lambda limit: ratios(counts(labels, scores, limit))["water_iou"])


@torch.inference_mode()
def predict(model, features, device, batch_size):
    model.eval()
    return np.concatenate([
        model(batch.to(device)).sigmoid().cpu().numpy()
        for batch in torch.from_numpy(features).split(batch_size)
    ])


def train(features, labels, splits, epochs, batch_size, seed, device):
    torch.manual_seed(seed)
    model = UNet(features.shape[1]).to(device)
    train_rows = splits == "train"
    val_rows = splits == "valid"
    training = TensorDataset(torch.from_numpy(features[train_rows]),
                             torch.from_numpy(labels[train_rows]))
    loader = DataLoader(training, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    cross_entropy = nn.BCEWithLogitsLoss()
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for image, label in loader:
            image, label = image.to(device), label.to(device)
            if not (label >= 0).any():
                continue
            optimizer.zero_grad()
            valid = label >= 0
            y = label[valid].to(dtype=torch.float32)
            logits = model(image)[valid]
            prob = logits.sigmoid()
            dice_loss = 1 - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
            (cross_entropy(logits, y) + dice_loss).backward()
            optimizer.step()
        val = predict(model, features[val_rows], device, batch_size)
        threshold = best_threshold(labels[val_rows], val, PROB_THRESHOLDS)
        iou = ratios(counts(labels[val_rows], val, threshold))["water_iou"]
        print(f"epoch {epoch:02} · validation water IoU {iou:.3f} at threshold {threshold:.2f}", flush=True)
        if iou > best_score:
            best_score = iou
            selected = (epoch, threshold, {key: value.detach().cpu().clone()
                                          for key, value in model.state_dict().items()})
    epoch, threshold, weights = selected
    model.load_state_dict(weights)
    return model, epoch, threshold


def write_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def show_example(output, demo, image, label, results, i, transform, crs):
    rgb = np.moveaxis(np.clip(image[2:5] * 2.3, 0, 1) ** 0.55, 0, 2)
    panels = [("Sentinel-2 RGB", rgb, None), ("Sentinel-1 VH", image[1], "gray"),
              ("Recorded surface water", label, "Blues")]
    for name, (scores, threshold) in results.items():
        if name in MODES:
            predicted = np.where(label >= 0, (scores[i] >= threshold).astype(np.int8), -1)
            panels.append((name, predicted, "Blues"))
            filename = name.replace(" ", "_").lower() + ".tif"
            mask = np.where(predicted < 0, np.uint8(255), predicted.astype(np.uint8))
            with rasterio.open(output / filename, "w", driver="GTiff", height=mask.shape[0],
                               width=mask.shape[1], count=1, dtype="uint8", nodata=255,
                               crs=crs, transform=Affine(*transform), compress="deflate") as raster:
                raster.write(mask, 1)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.8), layout="constrained")
    for ax, (title, values, cmap) in zip(axes.flat, panels):
        if cmap == "Blues":
            colors = plt.get_cmap(cmap).with_extremes(bad="#a4aba9")
            ax.imshow(np.ma.masked_less(values, 0), cmap=colors, vmin=0, vmax=1,
                      interpolation="nearest")
        else:
            ax.imshow(values, cmap=cmap, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.suptitle(f"Bolivia event holdout · {demo}\nWater in blue · masked pixels in grey", fontsize=14)
    fig.savefig(output / "bolivia-example.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sen1floods11-128"))
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Epochs, batch size, and threads must be positive.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    inputs, vh, mndwi, cirrus, labels, splits, chips, events, transforms, crs = load_data(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    valid = splits == "valid"
    results = {
        "Radar VH threshold": (vh, best_threshold(labels[valid], vh[valid], (14, 16, 18, 20, 22, 24, 26, 28))),
        "Optical MNDWI": (mndwi, best_threshold(labels[valid], mndwi[valid], (-.4, -.3, -.2, -.1, 0, .1, .2, .3))),
    }
    info = {}
    for name, channels in MODES.items():
        print(name, flush=True)
        features = np.ascontiguousarray(inputs[:, channels])
        model, epoch, threshold = train(features, labels, splits, args.epochs, args.batch_size, args.seed, device)
        predictions = predict(model, features, device, args.batch_size)
        results[name] = (predictions, threshold)
        torch.save({"state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                    "channels": channels, "threshold": threshold, "selected_epoch": epoch},
                   args.out / (name.replace(" ", "_").lower() + ".pt"))
        info[name] = {"selected_epoch": epoch, "threshold": threshold}

    cirrus_threshold = float(np.quantile(cirrus[valid][labels[valid] >= 0], .90))
    rows = []
    for split in EVALUATION:
        choose = splits == split
        for name, (scores, threshold) in results.items():
            for subset, mask in (("common_valid", None),
                                 ("high_cirrus_proxy", cirrus[choose] >= cirrus_threshold)):
                values = ratios(counts(labels[choose], scores[choose], threshold, mask))
                rows.append({"split": split, "subset": subset, "model": name, "chips": int(choose.sum()),
                             "threshold": threshold, **values})
                if subset == "common_valid":
                    print(f"{split:7} {name:20} IoU {values['water_iou']:.3f}  "
                          f"F1 {values['water_f1']:.3f}", flush=True)
    write_table(args.out / "metrics.csv", rows)

    candidates = np.flatnonzero((splits == "bolivia") & (labels == 1).any(axis=(1, 2)))
    water_share = (labels[candidates] == 1).sum(axis=(1, 2)) / (labels[candidates] >= 0).sum(axis=(1, 2))
    demo = candidates[np.argmin(np.abs(water_share - np.median(water_share)))]
    show_example(args.out, chips[demo], inputs[demo], labels[demo], results, demo,
                 transforms[demo], crs[demo])
    report = {
        "split_counts": {split: int((splits == split).sum()) for split in ("train", *EVALUATION)},
        "events": sorted(set(events)), "epochs": args.epochs, "seed": args.seed,
        "chip_shape": list(labels.shape[-2:]), "device": str(device),
        "cirrus_proxy_threshold_reflectance": cirrus_threshold,
        "example_chip": chips[demo], "selected_models": info, "torch": str(torch.__version__),
    }
    (args.out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
