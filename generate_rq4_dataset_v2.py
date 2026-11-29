"""
RQ4 dataset v2: session-based synthetic RF fingerprinting dataset (Sionna 2.2).

Changes from v1:
  * Identical-model devices: small unit-to-unit spread around one nominal radio
  * Sessions: each session has its own static multipath channel (Sionna 3GPP
    TDL-B or TDL-C, 20-100 ns delay spread), SNR level and small drift of the
    device impairments (temperature). Train/val/test split is BY SESSION.
  * Receiver front end: classical CFO estimation (STF coarse + LTF fine),
    CFO correction and AGC (unit power). X holds the corrected signal; the CFO
    estimate is saved separately in cfo_est_hz.npy.
  * Open-set and spoofing test sets:
        unknown       rogue devices never seen in training, claiming a random ID
        spoof_smart   rogue devices that pre-compensate their CFO to the target's
        spoof_replay  rogue devices that record a target packet and re-transmit it

Signal: 802.11a/g-style OFDM, same as v1 (320-sample preamble + 10 payload
symbols = 1,120 samples at 20 MHz).

Outputs (in --out):
    X.npy            float32 (packets, 1120, 2)  col 0 = I, col 1 = Q
    y.npy            int64   true transmitter ID (0-9 known, 10-14 rogue)
    claimed_id.npy   int64   identity the packet claims (= y for genuine)
    kind.npy         int64   0 genuine, 1 unknown, 2 spoof_smart, 3 spoof_replay
    session.npy      int64   session ID
    snr_db.npy       float32 per-packet SNR
    cfo_est_hz.npy   float32 receiver CFO estimate (removed from X)
    partition.json   packet indices: train / val / test (genuine, split by
                     session), unknown, spoof_smart, spoof_replay
    stats.json       per-channel mean/std over training packets
    meta.json        config, device values, session values, seed

Usage:
    python generate_rq4_dataset_v2.py --out rq4_dataset_v2
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch

import sionna
from sionna.phy import config
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.channel import AWGN, cir_to_time_channel
from sionna.phy.channel.tr38901 import TDL

from generate_rq4_dataset import (FS, FFT, CP, SCS, FC, N_PAYLOAD_SYM, PILOT_SC, LTF_SEQ,
                                  build_payload_chain, build_preamble, rapp)

N_SAMP = 320 + N_PAYLOAD_SYM * (FFT + CP)   # 1120

# ---------------------------------------------------------------------------
# Identical-model device spread (assumed; replace with the SDR datasheet)
# ---------------------------------------------------------------------------
DEVICE_MODEL = {
    "cfo_ppm":        ("uniform", -10.0, 10.0),  # oscillator tolerance
    "iq_gain_db":     ("normal", 0.0, 0.3),
    "iq_phase_deg":   ("normal", 0.0, 1.5),
    "dc_rel_mag":     ("uniform", 0.005, 0.04),
    "dc_phase_rad":   ("uniform", -np.pi, np.pi),
    "pa_smoothness":  ("normal", 2.5, 0.25),
    "pa_ibo_db":      ("normal", 7.0, 0.5),
    "pn_linewidth_hz": ("lognormal", 10.0, 0.3),  # median, sigma of log
}
SESSION_DRIFT_STD = {   # changes between sessions (temperature, warm-up)
    "cfo_ppm": 0.5, "iq_gain_db": 0.03, "iq_phase_deg": 0.2,
    "dc_rel_mag": 0.002, "pa_ibo_db": 0.2,
}
PACKET_JITTER_STD = {   # changes between packets
    "cfo_ppm": 0.2, "iq_gain_db": 0.02, "iq_phase_deg": 0.2,
    "dc_rel_mag": 0.002, "dc_phase_rad": 0.05, "pa_ibo_db": 0.1,
}
CHANNEL = {"models": ["B", "C"], "delay_spread_s": (20e-9, 100e-9),
           "speed": 0.0, "l_min": -6, "l_max": 26}
SNR_CENTRE_DB = (2.0, 28.0)   # per session
SNR_SPREAD_DB = 2.0           # per packet, +- around the session centre
REPLAY_RECORD_SNR_DB = 30.0   # attacker's recording of the target


def draw(spec, rng):
    kind, a, b = spec
    if kind == "uniform":
        return float(rng.uniform(a, b))
    if kind == "normal":
        return float(rng.normal(a, b))
    return float(a * np.exp(rng.normal(0, b)))   # lognormal


def draw_device(dev_id, rng):
    p = {k: draw(v, rng) for k, v in DEVICE_MODEL.items()}
    p["device_id"] = dev_id
    return p


def session_params(dev, rng):
    s = dict(dev)
    for k, sd in SESSION_DRIFT_STD.items():
        s[k] = dev[k] + rng.normal(0, sd)
    s["dc_rel_mag"] = max(0.0, s["dc_rel_mag"])
    return s


def tx_chain(x, p, rng, cfo_ppm=None):
    """Hardware impairments on unit-power baseband x.
    Order: IQ imbalance -> DC -> Rapp PA -> CFO + phase noise + random phase."""
    j = PACKET_JITTER_STD
    cfo = (p["cfo_ppm"] if cfo_ppm is None else cfo_ppm) + rng.normal(0, j["cfo_ppm"])
    g = 10 ** ((p["iq_gain_db"] + rng.normal(0, j["iq_gain_db"])) / 20)
    phi = np.deg2rad(p["iq_phase_deg"] + rng.normal(0, j["iq_phase_deg"]))
    dc = max(0.0, p["dc_rel_mag"] + rng.normal(0, j["dc_rel_mag"])) * \
        np.exp(1j * (p["dc_phase_rad"] + rng.normal(0, j["dc_phase_rad"])))
    a_sat = 10 ** ((p["pa_ibo_db"] + rng.normal(0, j["pa_ibo_db"])) / 20)

    mu = (1 + g * np.exp(-1j * phi)) / 2
    nu = (1 - g * np.exp(1j * phi)) / 2
    y = mu * x + nu * np.conj(x) + dc
    y = rapp(y, a_sat, p["pa_smoothness"])
    n = np.arange(len(y))
    pn = np.cumsum(rng.normal(0, np.sqrt(2 * np.pi * p["pn_linewidth_hz"] / FS), len(y)))
    y = y * np.exp(1j * (2 * np.pi * cfo * 1e-6 * FC * n / FS + pn
                         + rng.uniform(-np.pi, np.pi)))
    return y / np.sqrt(np.mean(np.abs(y) ** 2))


def session_channel(model, delay_spread):
    """Static discrete-time taps (l_min..l_max) of one Sionna TDL realisation."""
    tdl = TDL(model, delay_spread=delay_spread, carrier_frequency=FC,
              min_speed=CHANNEL["speed"], max_speed=CHANNEL["speed"])
    a, tau = tdl(batch_size=1, num_time_steps=1, sampling_frequency=FS)
    h = cir_to_time_channel(FS, a, tau, CHANNEL["l_min"], CHANNEL["l_max"])
    h = h.reshape(-1).numpy().astype(np.complex128)
    return h / np.sqrt(np.sum(np.abs(h) ** 2))


def apply_channel(x, h):
    y = np.convolve(x, h)                      # tap k <-> lag l_min + k
    return y[-CHANNEL["l_min"]: -CHANNEL["l_min"] + len(x)]


def rx_cfo_correct(r):
    """Classical CFO estimate: STF lag-16 (coarse), then LTF lag-64 (fine)."""
    c = np.angle(np.sum(np.conj(r[32:144]) * r[48:160])) * FS / (2 * np.pi * 16)
    n = np.arange(len(r))
    r1 = r * np.exp(-2j * np.pi * c * n / FS)
    f = np.angle(np.sum(np.conj(r1[192:256]) * r1[256:320])) * FS / (2 * np.pi * 64)
    cfo = c + f
    out = r * np.exp(-2j * np.pi * cfo * n / FS)
    return out / np.sqrt(np.mean(np.abs(out) ** 2)), cfo   # AGC to unit power


class PerPacketChannels:
    """Draws a new static TDL channel for every packet (training sessions with
    --train-channel per_packet). Uses its own numpy and torch random streams,
    so the val/test sessions are identical to the default (per-session) build."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.side_state = torch.Generator().manual_seed(seed % (2**63)).get_state()
        self.ref_ds = 100e-9
        self.tdl = {m: TDL(m, delay_spread=self.ref_ds, carrier_frequency=FC,
                           min_speed=CHANNEL["speed"], max_speed=CHANNEL["speed"])
                    for m in CHANNEL["models"]}

    def draw(self, n):
        models = self.rng.choice(CHANNEL["models"], n)
        ds = self.rng.uniform(*CHANNEL["delay_spread_s"], n)
        main = config.torch_rng(None)
        saved = main.get_state()
        main.set_state(self.side_state)
        taps = np.zeros([n, CHANNEL["l_max"] - CHANNEL["l_min"] + 1], np.complex128)
        for m, tdl in self.tdl.items():
            a, tau = tdl(batch_size=n, num_time_steps=1, sampling_frequency=FS)
            tau = tau * torch.tensor(ds / self.ref_ds, dtype=tau.dtype).reshape(-1, 1, 1, 1)
            h = cir_to_time_channel(FS, a, tau, CHANNEL["l_min"], CHANNEL["l_max"])
            h = h.reshape(n, -1).numpy().astype(np.complex128)
            taps[models == m] = h[models == m]
        self.side_state = main.get_state()
        main.set_state(saved)
        taps /= np.sqrt(np.sum(np.abs(taps) ** 2, 1, keepdims=True))
        return taps, models, ds


# LTF reference on all 64 bins (fftshift order: index 0 = subcarrier -32)
_LTF_REF = np.zeros(FFT, np.complex128)
_LTF_REF[np.arange(-26, 27) + FFT // 2] = LTF_SEQ
_USED = np.flatnonzero(_LTF_REF != 0)


def rx_equalize(r):
    """LTF-based MMSE equalisation, applied to the whole packet as a filter.
    Channel estimated on the 52 used subcarriers from the two LTF symbols;
    DC and guard bins are interpolated / held so the DC offset and PA
    spectral regrowth are not filtered out."""
    y1 = np.fft.fftshift(np.fft.fft(r[192:256], norm="ortho"))
    y2 = np.fft.fftshift(np.fft.fft(r[256:320], norm="ortho"))
    h = np.zeros(FFT, np.complex128)
    h[_USED] = (y1[_USED] + y2[_USED]) / 2 / _LTF_REF[_USED]
    n0 = np.mean(np.abs(y1[_USED] - y2[_USED]) ** 2) / 2
    k = np.arange(FFT) - FFT // 2
    h[k == 0] = (h[k == -1] + h[k == 1]) / 2
    h[k < -26] = h[k == -26]
    h[k > 26] = h[k == 26]
    g = np.conj(h) / (np.abs(h) ** 2 + n0)               # MMSE
    taps = np.roll(np.fft.ifft(np.fft.ifftshift(g)), FFT // 2)  # lag -32..31
    out = np.convolve(r, taps)[FFT // 2: FFT // 2 + len(r)]
    return out / np.sqrt(np.mean(np.abs(out) ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rq4_dataset_v2")
    ap.add_argument("--devices", type=int, default=10)
    ap.add_argument("--sessions", type=int, default=10, help="sessions per known device")
    ap.add_argument("--packets", type=int, default=150, help="packets per session")
    ap.add_argument("--split-sessions", default="6,2,2", help="train,val,test sessions per device")
    ap.add_argument("--rogues", type=int, default=5)
    ap.add_argument("--rogue-sessions", type=int, default=2, help="per rogue per attack type")
    ap.add_argument("--rogue-packets", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stream-seed", type=int, default=None,
                    help="seed for sessions/packets/channels only; devices still come from --seed "
                         "(use to generate extra recordings of the same devices)")
    ap.add_argument("--train-channel", choices=["session", "per_packet"], default="session",
                    help="per_packet: every training packet gets a new random channel")
    ap.add_argument("--equalize", action="store_true",
                    help="receiver applies LTF-based MMSE channel equalisation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    n_tr, n_va, n_te = map(int, args.split_sessions.split(","))
    assert n_tr + n_va + n_te == args.sessions

    ss = np.random.SeedSequence(args.seed)
    rng_dev, rng_ses, rng_pkt = [np.random.default_rng(s) for s in ss.spawn(3)]
    stream = args.seed
    if args.stream_seed is not None:
        stream = args.stream_seed
        rng_ses, rng_pkt = [np.random.default_rng(s)
                            for s in np.random.SeedSequence(stream).spawn(3)[1:]]
    config.seed = stream
    ppc = PerPacketChannels(stream + 7919) if args.train_channel == "per_packet" else None

    rg, rg_mapper, ofdm_mod = build_payload_chain()
    preamble = build_preamble()
    source = BinarySource()
    mappers = [Mapper("qam", 2), Mapper("qam", 4)]
    awgn = AWGN()

    known = [draw_device(d, rng_dev) for d in range(args.devices)]
    rogues = [draw_device(args.devices + r, rng_dev) for r in range(args.rogues)]
    devices = known + rogues

    # ---- session plan: (kind, transmitter, claimed id, split) -------------
    plan = []
    for d in range(args.devices):
        splits = ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te
        rng_ses.shuffle(splits)
        plan += [(0, d, d, s, args.packets) for s in splits]
    for kind, name in [(1, "unknown"), (2, "spoof_smart"), (3, "spoof_replay")]:
        for r in rogues:
            for _ in range(args.rogue_sessions):
                target = int(rng_ses.integers(0, args.devices))
                plan.append((kind, r["device_id"], target, name, args.rogue_packets))

    n_total = sum(p[4] for p in plan)
    X = np.zeros([n_total, N_SAMP, 2], np.float32)
    y = np.zeros(n_total, np.int64); claimed = np.zeros(n_total, np.int64)
    kinds = np.zeros(n_total, np.int64); sess = np.zeros(n_total, np.int64)
    snr = np.zeros(n_total, np.float32); cfo_est = np.zeros(n_total, np.float32)
    cfo_true = np.zeros(n_total, np.float32)
    part = {k: [] for k in ["train", "val", "test", "unknown", "spoof_smart", "spoof_replay"]}
    sessions_meta = []
    i0 = 0

    for sid, (kind, tx_id, claim, split, npk) in enumerate(plan):
        # session conditions
        model = str(rng_ses.choice(CHANNEL["models"]))
        ds = float(rng_ses.uniform(*CHANNEL["delay_spread_s"]))
        h = session_channel(model, ds)
        pkt_taps = None
        if ppc is not None and split == "train":
            pkt_taps, pkt_models, pkt_ds = ppc.draw(npk)
        snr_c = float(rng_ses.uniform(*SNR_CENTRE_DB))
        p_tx = session_params(devices[tx_id], rng_ses)
        p_tgt = session_params(devices[claim], rng_ses)
        smart_cfo = p_tgt["cfo_ppm"] + rng_ses.normal(0, 0.1) if kind == 2 else None
        replay_resid_ppm = float(rng_ses.normal(0, 0.5))
        sessions_meta.append({"session": sid, "kind": kind, "split": split,
                              "tx_device": tx_id, "claimed_id": claim,
                              "tdl_model": model, "delay_spread_ns": ds * 1e9,
                              "snr_centre_db": snr_c,
                              "tx_params": {k: p_tx[k] for k in DEVICE_MODEL}})

        # Sionna: bits -> QAM -> resource grid -> OFDM
        mod = rng_pkt.integers(0, 2, npk)
        pay = []
        for m in mappers:
            bits = source([npk, 1, 1, rg.num_data_symbols * m.constellation.num_bits_per_symbol])
            pay.append(ofdm_mod(rg_mapper(m(bits)))[:, 0, 0].numpy())
        base = np.where(mod[:, None] == 0, pay[0], pay[1])
        base = np.concatenate([np.broadcast_to(preamble, (npk, 320)), base], 1).astype(np.complex128)
        base /= np.sqrt(np.mean(np.abs(base) ** 2, 1, keepdims=True))

        sig = np.zeros_like(base)
        for k in range(npk):
            if kind == 3:   # replay: target radio -> recording -> attacker radio
                rec = tx_chain(base[k], p_tgt, rng_pkt)
                s = 10 ** (-REPLAY_RECORD_SNR_DB / 20) / np.sqrt(2)
                rec = rec + s * (rng_pkt.normal(size=N_SAMP) + 1j * rng_pkt.normal(size=N_SAMP))
                rec /= np.sqrt(np.mean(np.abs(rec) ** 2))
                sig[k] = tx_chain(rec, p_tx, rng_pkt, cfo_ppm=replay_resid_ppm)
            else:
                sig[k] = tx_chain(base[k], p_tx, rng_pkt, cfo_ppm=smart_cfo)
            sig[k] = apply_channel(sig[k], h if pkt_taps is None else pkt_taps[k])
        sig /= np.sqrt(np.mean(np.abs(sig) ** 2, 1, keepdims=True))

        snr_k = np.clip(snr_c + rng_pkt.uniform(-SNR_SPREAD_DB, SNR_SPREAD_DB, npk), 0, 30)
        no = torch.tensor(10 ** (-snr_k / 10), dtype=torch.float32)
        rx = awgn(torch.tensor(sig, dtype=torch.complex64), no).numpy().astype(np.complex128)

        sl = slice(i0, i0 + npk)
        for k in range(npk):
            out, f = rx_cfo_correct(rx[k])
            if args.equalize:
                out = rx_equalize(out)
            X[i0 + k, :, 0], X[i0 + k, :, 1] = out.real, out.imag
            cfo_est[i0 + k] = f
        y[sl], claimed[sl], kinds[sl], sess[sl], snr[sl] = tx_id, claim, kind, sid, snr_k
        if kind == 3:
            cfo_true[sl] = (p_tgt["cfo_ppm"] + replay_resid_ppm) * 1e-6 * FC
        else:
            cfo_true[sl] = (smart_cfo if kind == 2 else p_tx["cfo_ppm"]) * 1e-6 * FC
        part[split] += list(range(i0, i0 + npk))
        i0 += npk
        if (sid + 1) % 20 == 0:
            print(f"  session {sid + 1}/{len(plan)}  ({time.time() - t0:.1f} s)")

    tr = np.array(part["train"])
    flat = X[tr].reshape(-1, 2)
    stats = {"mean": flat.mean(0).astype(float).tolist(), "std": flat.std(0).astype(float).tolist(),
             "channels": ["I", "Q"], "computed_on": "train packets only",
             "num_train_packets": int(len(tr))}
    meta = {
        "description": "RQ4 synthetic OFDM RF fingerprinting dataset v2 (Sionna), session-based",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "versions": {"sionna": sionna.__version__, "torch": torch.__version__, "numpy": np.__version__},
        "args": vars(args),
        "signal": {"standard": "802.11a/g-style OFDM (legacy preamble + payload, no SIGNAL field)",
                   "sample_rate_hz": FS, "fft_size": FFT, "cyclic_prefix": CP,
                   "subcarrier_spacing_hz": SCS, "pilot_subcarriers": PILOT_SC,
                   "preamble_samples": 320, "payload_ofdm_symbols": N_PAYLOAD_SYM,
                   "samples_per_packet": N_SAMP, "modulations": ["QPSK", "16QAM"],
                   "layout": "X[packet, sample, 0] = I, X[packet, sample, 1] = Q"},
        "receiver": {"cfo_correction": "STF lag-16 coarse + LTF lag-64 fine, applied to whole packet",
                     "equalization": ("LTF-based MMSE, 64-tap filter over whole packet; DC/guard bins "
                                      "interpolated/held") if args.equalize else "none",
                     "agc": "unit average power per packet",
                     "timing": "perfect (packet starts at sample 0)",
                     "not_removed": "channel, random carrier phase, other impairments"},
        "channel": {"type": "Sionna 3GPP TDL, static per session", **CHANNEL,
                    "train_channel": ("new random channel per training packet; val/test static per session"
                                      if args.train_channel == "per_packet" else "static per session"),
                    "snr_centre_db": SNR_CENTRE_DB, "snr_spread_db": SNR_SPREAD_DB},
        "device_model": DEVICE_MODEL, "session_drift_std": SESSION_DRIFT_STD,
        "packet_jitter_std": PACKET_JITTER_STD,
        "attacks": {"unknown": "rogue device claims a random known ID",
                    "spoof_smart": "rogue device pre-compensates CFO to the target's (0.1 ppm error)",
                    "spoof_replay": f"target packet recorded at {REPLAY_RECORD_SNR_DB} dB SNR, "
                                    "re-transmitted through the rogue radio (0.5 ppm residual CFO)"},
        "kind_codes": {"0": "genuine", "1": "unknown", "2": "spoof_smart", "3": "spoof_replay"},
        "split": {k: len(v) for k, v in part.items()},
        "devices": devices, "sessions": sessions_meta,
    }
    for name, arr in [("X", X), ("y", y), ("claimed_id", claimed), ("kind", kinds),
                      ("session", sess), ("snr_db", snr), ("cfo_est_hz", cfo_est),
                      ("cfo_true_hz", cfo_true)]:
        np.save(os.path.join(args.out, f"{name}.npy"), arr)
    with open(os.path.join(args.out, "partition.json"), "w") as f:
        json.dump(part, f)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Saved {n_total} packets to {args.out}/ in {time.time() - t0:.1f} s  "
          f"split sizes {meta['split']}")


if __name__ == "__main__":
    main()
