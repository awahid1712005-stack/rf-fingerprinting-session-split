"""
Evaluate a trained closed-set model (version A or B) on RQ4 dataset v2.

Reports on the genuine test sessions: per-slice and per-packet (prob_sum)
accuracy, accuracy by SNR band and by device, and the confusion matrix.
For the unknown / spoof sets it reports how often the closed-set model
outputs the identity the packet claims (i.e. how often the attacker would
be accepted if the classifier output were used for authentication).

It also reports the equal error rate (EER) for each attack set. The score of a
packet is the probability the model gives to the identity the packet claims.
Genuine test packets are scored against their own identity, attack packets
against the identity they claim. Sweeping a threshold over the score gives the
false accept rate (FAR, attack packets at or above the threshold) and the false
reject rate (FRR, genuine packets below it); the EER is where the two are equal.

    python eval_v2.py --data rq4_dataset_v2 --model model_A.pt --out results_A.json
    python eval_v2.py --data rq4_dataset_v2 --model model_B.pt --batch-norm --max-start 122 --out results_B.json
"""

import argparse
import json
import os

import numpy as np
import torch

from rq4_data import load_rq4, packet_slices
from rq4_model import BaselineCNN


def equal_error_rate(genuine, impostor):
    """EER and its threshold from genuine and impostor scores (higher = more genuine)."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    thr = np.unique(np.concatenate([genuine, impostor, [np.inf]]))
    far = np.array([np.mean(impostor >= t) for t in thr])
    frr = np.array([np.mean(genuine < t) for t in thr])
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


@torch.no_grad()
def run(model, X, idx, stats, max_start):
    probs, slice_preds = [], []
    for p in idx:
        pr = torch.softmax(model(packet_slices(X, p, stats, max_start=max_start)), 1)
        probs.append(pr.sum(0).numpy() / len(pr))
        slice_preds.append(pr.argmax(1).numpy())
    return np.array(probs), slice_preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rq4_dataset_v2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-norm", action="store_true")
    ap.add_argument("--max-start", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    X, y, part, stats = load_rq4(args.data)
    claimed = np.load(os.path.join(args.data, "claimed_id.npy"))
    snr = np.load(os.path.join(args.data, "snr_db.npy"))
    n_cls = int(y[part["train"]].max()) + 1
    model = BaselineCNN(n_cls, batch_norm=args.batch_norm)
    model.load_state_dict(torch.load(args.model))
    model.eval()

    te = np.array(part["test"])
    prob, sp = run(model, X, te, stats, args.max_start)
    pred = prob.argmax(1)
    ok = pred == y[te]
    res = {
        "test_packets": int(len(te)),
        "slices_per_packet": int(len(sp[0])),
        "per_slice_acc": float(np.mean(np.concatenate([s == y[p] for s, p in zip(sp, te)]))),
        "per_packet_acc": float(ok.mean()),
        "by_snr": {}, "by_device": {},
        "confusion": np.zeros([n_cls, n_cls], int).tolist(),
    }
    for lo, hi in [(0, 10), (10, 20), (20, 30.01)]:
        m = (snr[te] >= lo) & (snr[te] < hi)
        res["by_snr"][f"{lo}-{int(hi)} dB"] = {"acc": float(ok[m].mean()), "n": int(m.sum())}
    conf = np.zeros([n_cls, n_cls], int)
    for t, p in zip(y[te], pred):
        conf[t, p] += 1
    res["confusion"] = conf.tolist()
    res["by_device"] = {int(d): float(ok[y[te] == d].mean()) for d in range(n_cls)}
    # Session purity: share of a test session's packets given the single most
    # common label. Near 1.0 = the model reacts to session conditions (channel).
    ses = np.load(os.path.join(args.data, "session.npy"))[te]
    res["test_session_purity"] = float(np.mean(
        [np.bincount(pred[ses == s]).max() / np.sum(ses == s) for s in np.unique(ses)]))
    res["mean_max_prob_genuine"] = float(prob.max(1).mean())

    genuine_score = prob[np.arange(len(te)), y[te]]
    res["attacks"] = {}
    for name in ["unknown", "spoof_smart", "spoof_replay"]:
        idx = np.array(part[name])
        pa, _ = run(model, X, idx, stats, args.max_start)
        eer, eer_thr = equal_error_rate(genuine_score, pa[np.arange(len(idx)), claimed[idx]])
        res["attacks"][name] = {
            "packets": int(len(idx)),
            "accepted_as_claimed_id": float(np.mean(pa.argmax(1) == claimed[idx])),
            "mean_max_prob": float(pa.max(1).mean()),
            "eer": eer,
            "eer_threshold": eer_thr,
        }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "confusion"}, indent=1))
    print("confusion (rows = true, cols = predicted):\n", conf)


if __name__ == "__main__":
    main()
