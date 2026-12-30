"""Train the 3D U-Net cell detector on both embryos.

Usage, from the code folder: python train_unet.py [steps] [output file]
Every 10th video is held out and never used for training.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import zarr
from scipy.ndimage import gaussian_filter

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
OUTPUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "unet_both.pt"

train_dir = Path(__file__).resolve().parent.parent / "Data" / "train"
scale = np.array([1.625, 0.40625, 0.40625])   # z, y, x in µm
crop_size = (32, 128, 128)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(),
        nn.Conv3d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = block(1, 16)
        self.down2 = block(16, 32)
        self.bottom = block(32, 64)
        self.pool = nn.MaxPool3d((1, 2, 2))
        self.up = nn.Upsample(scale_factor=(1, 2, 2))
        self.dec2 = block(64 + 32, 32)
        self.dec1 = block(32 + 16, 16)
        self.out = nn.Conv3d(16, 1, kernel_size=1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(self.pool(a))
        c = self.bottom(self.pool(b))
        y = self.dec2(torch.cat([self.up(c), b], dim=1))
        y = self.dec1(torch.cat([self.up(y), a], dim=1))
        return self.out(y)


def load_nodes(path):
    g = zarr.open_group(path, mode="r")
    n = pd.DataFrame({k: g[f"nodes/props/{k}/values"][:] for k in "tzyx"})
    n["video"] = path.stem
    return n


def make_target(points, shape, sigma_um=1.5):
    grid = np.indices(shape).reshape(3, -1).T * scale
    target = np.zeros(len(grid))
    for p in points:
        d = np.linalg.norm(grid - p * scale, axis=1)
        target = np.maximum(target, np.exp(-d**2 / (2 * sigma_um**2)))
    return target.reshape(shape).astype("float32")


def make_sample(seed):
    rng = np.random.default_rng(seed)
    video, t = keys[rng.integers(len(keys))]
    points = groups[(video, t)]
    frame = zarr.open_group(train_dir / f"{video}.zarr", mode="r")["0"][int(t)]

    center = points[rng.integers(len(points))]
    start = np.array([np.clip(c - rng.integers(s), 0, f - s)
                      for c, s, f in zip(center, crop_size, frame.shape)])
    crop = tuple(slice(a, a + s) for a, s in zip(start, crop_size))

    smooth = gaussian_filter(frame.astype("float32"), sigma=(0.5, 2, 2))
    target = make_target(points - start, crop_size)
    mask = (target > 0.01) | (smooth[crop] < np.median(smooth))
    low, high = np.quantile(frame, [0.01, 0.999])
    x = ((frame[crop] - low) / max(high - low, 1)).astype("float32")

    # Random flips give the model more variety from the same labels
    axes = [axis for axis in range(3) if rng.random() < 0.5]
    return [np.flip(a, axes).copy() for a in (x, target, mask.astype("float32"))]


def loss_fn(output, target, mask):
    pred = torch.sigmoid(output)
    weight = mask * (1 + 50 * target)
    return (weight * (pred - target) ** 2).sum() / weight.sum()


nodes = pd.concat([load_nodes(p) for p in sorted(train_dir.glob("*.geff"))], ignore_index=True)
all_videos = sorted(nodes["video"].unique())
val_videos = all_videos[::10]
train_nodes = nodes[~nodes["video"].isin(val_videos)]
groups = {key: g[["z", "y", "x"]].to_numpy() for key, g in train_nodes.groupby(["video", "t"])}
keys = list(groups)
print(len(keys), "labelled frames,", len(val_videos), "videos held out, device:", device, flush=True)

torch.manual_seed(0)
model = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# The learning rate falls smoothly to almost 0, so the final weights are more stable
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
losses = []
begin = time.time()

with ThreadPoolExecutor(3) as pool:
    pending = [pool.submit(make_sample, seed) for seed in range(8)]
    for step in range(STEPS):
        sample = pending.pop(0).result()
        pending.append(pool.submit(make_sample, step + 8))
        x, t, m = [torch.from_numpy(a)[None, None].to(device) for a in sample]
        loss = loss_fn(model(x), t, m)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if (step + 1) % 100 == 0 or step + 1 == STEPS:
            print(step + 1, round(np.mean(losses[-100:]), 4), f"{time.time() - begin:.0f} s", flush=True)
            torch.save(model.state_dict(), OUTPUT)
