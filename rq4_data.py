"""
PyTorch data loading for the RQ4 dataset, following the Jian et al. 2020 baseline:
198-sample slices, per-channel (I/Q) normalisation with training-set stats,
channels-first tensors (batch, 2, 198) for Conv1d, and per-packet prob_sum voting.
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

SLICE_LEN = 198
TEST_STRIDE = 16


def load_rq4(folder):
    """Load arrays and json files. X is memory-mapped to keep RAM low."""
    X = np.load(os.path.join(folder, "X.npy"), mmap_mode="r")
    y = np.load(os.path.join(folder, "y.npy"))
    with open(os.path.join(folder, "partition.json")) as f:
        part = json.load(f)
    with open(os.path.join(folder, "stats.json")) as f:
        stats = json.load(f)
    return X, y, part, stats


class RandomSliceDataset(Dataset):
    """Training set: `slices_per_packet` random 198-sample windows per packet.
    New random positions are drawn every time an item is requested, so each
    epoch sees different windows. Packets of length <= 199 are dropped."""

    def __init__(self, X, y, indices, stats, slices_per_packet=10, seed=0,
                 max_start=None):
        # max_start limits window start positions, e.g. 122 keeps every
        # window inside the 320-sample preamble. None = anywhere in the packet.
        self.max_start = max_start
        self.idx = [i for i in indices if X.shape[1] > SLICE_LEN + 1]
        self.X, self.y = X, y
        self.k = slices_per_packet
        self.mean = np.asarray(stats["mean"], np.float32)
        self.std = np.asarray(stats["std"], np.float32)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx) * self.k

    def __getitem__(self, i):
        p = self.idx[i // self.k]
        hi = self.X.shape[1] - SLICE_LEN
        if self.max_start is not None:
            hi = min(hi, self.max_start)
        s = self.rng.integers(0, hi + 1)
        x = (np.asarray(self.X[p, s:s + SLICE_LEN]) - self.mean) / self.std
        return torch.from_numpy(x.T.copy()), int(self.y[p])   # (2, 198)


def packet_slices(X, p, stats, stride=TEST_STRIDE, max_start=None):
    """All 198-sample windows of packet p with the given stride -> (n, 2, 198)."""
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    x = (np.asarray(X[p]) - mean) / std
    hi = x.shape[0] - SLICE_LEN if max_start is None else min(max_start, x.shape[0] - SLICE_LEN)
    starts = np.arange(0, hi + 1, stride)
    w = np.stack([x[s:s + SLICE_LEN].T for s in starts])
    return torch.from_numpy(w)


@torch.no_grad()
def evaluate_prob_sum(model, X, y, indices, stats, n_classes, stride=TEST_STRIDE,
                      max_start=None):
    """Per-slice accuracy and per-packet accuracy with prob_sum voting
    (sum softmax over all slices of a packet, then argmax)."""
    model.eval()
    slice_ok = slice_n = pkt_ok = 0
    conf = np.zeros([n_classes, n_classes], np.int64)
    for p in indices:
        w = packet_slices(X, p, stats, stride, max_start)
        prob = torch.softmax(model(w), dim=1)
        slice_ok += int((prob.argmax(1) == int(y[p])).sum())
        slice_n += len(w)
        pred = int(prob.sum(0).argmax())
        pkt_ok += pred == int(y[p])
        conf[int(y[p]), pred] += 1
    return {"slice_acc": slice_ok / slice_n,
            "packet_acc": pkt_ok / len(indices),
            "confusion": conf}
