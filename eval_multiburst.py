"""
Multi-packet decision: combine N consecutive packets from the same test session
(same transmitter) by summing their per-packet probabilities, then take argmax.
N = 1 is the normal per-packet result.

    python eval_multiburst.py --data rq4_dataset_v4 --model model_B_v4.pt --batch-norm --max-start 122
"""

import argparse
import json
import os

import numpy as np
import torch

from rq4_data import load_rq4
from rq4_model import BaselineCNN
from eval_v2 import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rq4_dataset_v4")
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-norm", action="store_true")
    ap.add_argument("--max-start", type=int, default=None)
    ap.add_argument("--bursts", default="1,2,3,5,10")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    X, y, part, stats = load_rq4(args.data)
    ses = np.load(os.path.join(args.data, "session.npy"))
    snr = np.load(os.path.join(args.data, "snr_db.npy"))
    n_cls = int(y[part["train"]].max()) + 1
    model = BaselineCNN(n_cls, batch_norm=args.batch_norm)
    model.load_state_dict(torch.load(args.model))
    model.eval()

    te = np.array(part["test"])
    prob, _ = run(model, X, te, stats, args.max_start)
    res = {}
    for n in map(int, args.bursts.split(",")):
        ok, grp_snr = [], []
        for s in np.unique(ses[te]):
            idx = np.flatnonzero(ses[te] == s)
            for g in range(0, len(idx) - n + 1, n):
                sel = idx[g:g + n]
                ok.append(prob[sel].sum(0).argmax() == y[te[sel[0]]])
                grp_snr.append(snr[te[sel]].mean())
        ok, grp_snr = np.array(ok), np.array(grp_snr)
        res[n] = {"acc": float(ok.mean()), "groups": int(len(ok)),
                  "by_snr": {f"{lo}-{hi} dB": float(ok[(grp_snr >= lo) & (grp_snr < hi)].mean())
                             for lo, hi in [(0, 10), (10, 20), (20, 31)]}}
        print(f"{n:>2} packets: acc {ok.mean():.3f}  by SNR {res[n]['by_snr']}")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
