"""
Merge extra training/validation sessions (same devices, different --stream-seed)
into a base RQ4 dataset. Test and attack packets come only from the base, so
results stay comparable with the base dataset.

    python merge_datasets.py --base rq4_dataset_v3_ppc_eq --extra rq4_extra_2027 --out rq4_dataset_v4
"""

import argparse
import json
import os

import numpy as np

ARRAYS = ["X", "y", "claimed_id", "kind", "session", "snr_db", "cfo_est_hz", "cfo_true_hz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    mb = json.load(open(os.path.join(args.base, "meta.json")))
    me = json.load(open(os.path.join(args.extra, "meta.json")))
    n_known = mb["args"]["devices"]
    assert mb["devices"][:n_known] == me["devices"][:n_known], "extra data must use the same devices"

    pb = json.load(open(os.path.join(args.base, "partition.json")))
    pe = json.load(open(os.path.join(args.extra, "partition.json")))
    n_base = len(np.load(os.path.join(args.base, "y.npy")))
    ses_off = int(np.load(os.path.join(args.base, "session.npy")).max()) + 1

    for name in ARRAYS:
        a = np.load(os.path.join(args.base, f"{name}.npy"))
        b = np.load(os.path.join(args.extra, f"{name}.npy"))
        if name == "session":
            b = b + ses_off
        np.save(os.path.join(args.out, f"{name}.npy"), np.concatenate([a, b]))

    part = dict(pb)
    part["train"] = pb["train"] + [i + n_base for i in pe["train"]]
    part["val"] = pb["val"] + [i + n_base for i in pe["val"]]
    assert not pe["test"] and not pe.get("unknown"), "extra set must not contain test/attack packets"
    with open(os.path.join(args.out, "partition.json"), "w") as f:
        json.dump(part, f)

    X = np.load(os.path.join(args.out, "X.npy"), mmap_mode="r")
    flat = np.asarray(X[np.array(part["train"])]).reshape(-1, 2)
    stats = {"mean": flat.mean(0).astype(float).tolist(), "std": flat.std(0).astype(float).tolist(),
             "channels": ["I", "Q"], "computed_on": "train packets only",
             "num_train_packets": len(part["train"])}
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    for s in me["sessions"]:
        s["session"] += ses_off
        s["source"] = "extra"
    meta = dict(mb)
    meta["description"] = mb["description"] + " + extra train/val sessions (merged)"
    meta["merged_from"] = {"base": args.base, "base_args": mb["args"],
                           "extra": args.extra, "extra_args": me["args"],
                           "note": "test and attack packets come from the base dataset only"}
    meta["sessions"] = mb["sessions"] + me["sessions"]
    meta["split"] = {k: len(v) for k, v in part.items()}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("merged split sizes:", meta["split"])


if __name__ == "__main__":
    main()
