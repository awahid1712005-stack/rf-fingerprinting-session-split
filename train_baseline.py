"""
Train the baseline CNN on the RQ4 dataset (CPU-friendly).

Defaults follow the paper's baseline: Adam, lr 1e-4, batch 512, up to 25 epochs,
early stopping with patience 1 on validation loss, cross-entropy.

    python train_baseline.py --data rq4_dataset
    python train_baseline.py --data rq4_dataset --epochs 3    # quick check
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rq4_data import load_rq4, RandomSliceDataset, evaluate_prob_sum
from rq4_model import BaselineCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rq4_dataset")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="none",
                    help="cosine: learning rate decays smoothly to ~0 over --epochs")
    ap.add_argument("--monitor", choices=["val_loss", "val_acc"], default="val_loss",
                    help="metric for early stopping and best-model saving")
    ap.add_argument("--slices", type=int, default=10, help="random slices per packet per epoch")
    ap.add_argument("--max-start", type=int, default=None,
                    help="limit window starts (122 = preamble only); default: whole packet")
    ap.add_argument("--batch-norm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="baseline_cnn.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    X, y, part, stats = load_rq4(args.data)
    n_cls = int(y[part["train"]].max()) + 1   # known devices only
    train_ds = RandomSliceDataset(X, y, part["train"], stats, args.slices, args.seed, args.max_start)
    val_ds = RandomSliceDataset(X, y, part["val"], stats, args.slices, args.seed + 1, args.max_start)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch)

    model = BaselineCNN(n_cls, batch_norm=args.batch_norm)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
             if args.lr_schedule == "cosine" else None)
    best, bad, history = np.inf, 0, []
    sign = 1.0 if args.monitor == "val_loss" else -1.0   # minimise loss, maximise acc

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl = tc = tn = 0
        for xb, yb in train_dl:
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); tn += len(yb)
        model.eval()
        vl = vc = vn = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                out = model(xb)
                vl += loss_fn(out, yb).item() * len(yb); vc += (out.argmax(1) == yb).sum().item(); vn += len(yb)
        rec = {"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn,
               "val_loss": vl / vn, "val_acc": vc / vn, "lr": opt.param_groups[0]["lr"],
               "sec": time.time() - t0}
        if sched is not None:
            sched.step()
        history.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}))
        if sign * rec[args.monitor] < best:
            best, bad = sign * rec[args.monitor], 0
            torch.save(model.state_dict(), args.save)
        else:
            bad += 1
            if bad > args.patience - 1:
                print("early stopping")
                break

    model.load_state_dict(torch.load(args.save))
    res = evaluate_prob_sum(model, X, y, part["test"], stats, n_cls, max_start=args.max_start)
    print(f"TEST  per-slice acc {res['slice_acc']:.4f}   per-packet acc (prob_sum) {res['packet_acc']:.4f}")
    print("confusion (rows = true device, cols = predicted):\n", res["confusion"])


if __name__ == "__main__":
    main()
