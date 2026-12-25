"""Convert the MATLAB RQ4 dataset into the .npy files the PyTorch code reads.

Usage:  python mat_to_npy.py rq4_matlab_dataset

Writes X.npy (packets x 1120 x 2, float32), y.npy, session.npy, split_id.npy,
snr_db.npy, cfo_true_hz.npy, cfo_est_hz.npy and channel.npy next to the
.mat file. partition.json and stats.json are already in the Sionna format.
"""
import pathlib
import sys

import h5py
import numpy as np

folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "rq4_matlab_dataset")
with h5py.File(folder / "rq4_dataset.mat", "r") as f:
    # MATLAB stores arrays column-major, so h5py sees the dimensions reversed.
    X = np.array(f["X"]).transpose(2, 1, 0).astype(np.float32)
    np.save(folder / "X.npy", X)
    for name in ["y", "session", "split_id", "snr_db", "cfo_true_hz", "cfo_est_hz", "channel"]:
        np.save(folder / f"{name}.npy", np.array(f[name]).ravel())
print("X.npy", X.shape)
