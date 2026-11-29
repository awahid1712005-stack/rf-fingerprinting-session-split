"""
RQ4 synthetic RF fingerprinting dataset generator (Sionna 2.2, PyTorch backend).

Builds 802.11a/g-style OFDM packets (20 MHz, 64-FFT, 16-sample CP, 52 used
subcarriers), applies fixed per-device hardware impairments plus small
per-packet jitter, passes them through AWGN, and saves time-domain I/Q.

Outputs (in --out folder):
    X.npy           float32 (packets, samples, 2)   col 0 = I, col 1 = Q
    y.npy           int64   (packets,)              device ID 0..N-1
    partition.json  train / val / test packet indices (stratified per device)
    meta.json       signal config, per-device impairments, per-packet values, seed
    stats.json      per-channel mean and std over TRAINING packets only

Usage:
    python generate_rq4_dataset.py --out rq4_dataset
    python generate_rq4_dataset.py --out rq4_small --devices 4 --packets 50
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
from sionna.phy.ofdm import (ResourceGrid, ResourceGridMapper, PilotPattern,
                             OFDMModulator)
from sionna.phy.channel import AWGN

# ---------------------------------------------------------------------------
# Signal configuration (802.11a/g, 20 MHz)
# ---------------------------------------------------------------------------
FS = 20e6                 # sample rate [Hz]
FFT = 64
CP = 16
SCS = FS / FFT            # 312.5 kHz
FC = 2.4e9                # carrier used to convert ppm to Hz
N_PAYLOAD_SYM = 10
PILOT_SC = [-21, -7, 7, 21]
PILOT_BASE = np.array([1, 1, 1, -1], dtype=np.complex64)

# 802.11a pilot polarity sequence p_0..p_126 (IEEE 802.11-2020, Eq. 17-25)
POLARITY = np.array([
    1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1,
    1, -1, 1, 1, 1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, -1,
    -1, -1, 1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1, 1,
    -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1,
    1, 1, -1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1,
    1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1], dtype=np.float32)

# Short training field, subcarriers -26..26 (before sqrt(13/6) scaling)
STF_SEQ = np.array([
    0, 0, 1+1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, -1-1j, 0, 0, 0, -1-1j,
    0, 0, 0, 1+1j, 0, 0, 0, 0, 0, 0, 0, -1-1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j,
    0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0], dtype=np.complex64)
STF_SEQ *= np.sqrt(13 / 6)

# Long training field, subcarriers -26..26
LTF_SEQ = np.array([
    1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1,
    1, 1, 1, 1, 0, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1,
    -1, 1, -1, 1, -1, 1, 1, 1, 1], dtype=np.complex64)

# ---------------------------------------------------------------------------
# Impairment ranges (starting values to tune; not taken from the paper)
# ---------------------------------------------------------------------------
DEVICE_RANGES = {
    "cfo_ppm":        (-20.0, 20.0),   # uniform
    "iq_gain_db":     (-1.0, 1.0),     # uniform
    "iq_phase_deg":   (-5.0, 5.0),     # uniform
    "dc_rel_mag":     (0.0, 0.05),     # uniform, relative to signal RMS
    "dc_phase_rad":   (-np.pi, np.pi),
    "pa_smoothness":  (1.5, 3.5),      # Rapp p
    "pa_ibo_db":      (4.0, 10.0),     # input back-off: A_sat = RMS * 10^(IBO/20)
    "pn_linewidth_hz": (1.0, 30.0),    # Wiener phase noise 3 dB linewidth
}
JITTER_STD = {                         # per-packet Gaussian jitter (std)
    "cfo_ppm": 0.2,
    "iq_gain_db": 0.02,
    "iq_phase_deg": 0.2,
    "dc_rel_mag": 0.002,
    "dc_phase_rad": 0.05,
    "pa_ibo_db": 0.1,
}
SNR_RANGE_DB = (0.0, 30.0)


def sc_to_col(k):
    """Map subcarrier index k in [-32, 31] to Sionna grid column (0 = -32)."""
    return k + FFT // 2


def build_payload_chain():
    """Sionna resource grid for the payload: 52 used subcarriers, 4 pilots."""
    num_eff = 52  # -26..-1, 1..26
    eff_sc = [k for k in range(-26, 27) if k != 0]
    mask = np.zeros([1, 1, N_PAYLOAD_SYM, num_eff], dtype=np.int32)
    for k in PILOT_SC:
        mask[0, 0, :, eff_sc.index(k)] = 1
    # Pilots are mapped symbol by symbol, lowest subcarrier first.
    # Payload symbol n uses polarity p_{n+1} (p_0 belongs to the SIGNAL field).
    pilots = np.concatenate([PILOT_BASE * POLARITY[(n + 1) % 127]
                             for n in range(N_PAYLOAD_SYM)])
    pp = PilotPattern(mask, pilots[None, None, :])
    rg = ResourceGrid(num_ofdm_symbols=N_PAYLOAD_SYM, fft_size=FFT,
                      subcarrier_spacing=SCS, cyclic_prefix_length=CP,
                      num_guard_carriers=(6, 5), dc_null=True, pilot_pattern=pp)
    assert rg.num_effective_subcarriers == 52
    assert rg.num_data_symbols == 48 * N_PAYLOAD_SYM
    return rg, ResourceGridMapper(rg), OFDMModulator(cyclic_prefix_length=CP)


def build_preamble():
    """Legacy preamble: 160-sample STF + 160-sample LTF (32 GI2 + 2 x 64)."""
    mod = OFDMModulator(cyclic_prefix_length=0)
    grid = np.zeros([2, FFT], dtype=np.complex64)
    for i, k in enumerate(range(-26, 27)):
        grid[0, sc_to_col(k)] = STF_SEQ[i]
        grid[1, sc_to_col(k)] = LTF_SEQ[i]
    t = mod(torch.tensor(grid)[:, None, :]).numpy()  # [2, 64]
    stf_sym, ltf_sym = t[0], t[1]
    stf = np.tile(stf_sym, 3)[:160]          # 64-periodic signal is 16-periodic
    ltf = np.concatenate([ltf_sym[-32:], ltf_sym, ltf_sym])
    return np.concatenate([stf, ltf]).astype(np.complex64)  # 320 samples


def draw_devices(n_dev, rng):
    devs = []
    for d in range(n_dev):
        p = {k: float(rng.uniform(*v)) for k, v in DEVICE_RANGES.items()}
        p["device_id"] = d
        p["cfo_hz"] = p["cfo_ppm"] * 1e-6 * FC
        devs.append(p)
    return devs


def rapp(x, a_sat, p):
    r = np.abs(x)
    g = 1.0 / (1.0 + (r / a_sat) ** (2 * p)) ** (1.0 / (2 * p))
    return x * g


def apply_impairments(x, dev, rng):
    """Apply TX hardware impairments to unit-power baseband x (complex128).

    Order: IQ imbalance -> DC offset (LO leakage) -> PA (Rapp) ->
           CFO + phase noise + random carrier phase.
    Returns impaired signal and the per-packet values actually used.
    """
    j = JITTER_STD
    cfo_ppm = dev["cfo_ppm"] + rng.normal(0, j["cfo_ppm"])
    g_db = dev["iq_gain_db"] + rng.normal(0, j["iq_gain_db"])
    ph_deg = dev["iq_phase_deg"] + rng.normal(0, j["iq_phase_deg"])
    dc_mag = max(0.0, dev["dc_rel_mag"] + rng.normal(0, j["dc_rel_mag"]))
    dc_ph = dev["dc_phase_rad"] + rng.normal(0, j["dc_phase_rad"])
    ibo_db = dev["pa_ibo_db"] + rng.normal(0, j["pa_ibo_db"])
    phase0 = rng.uniform(-np.pi, np.pi)

    # IQ imbalance: y = mu*x + nu*conj(x)
    g = 10 ** (g_db / 20)
    phi = np.deg2rad(ph_deg)
    mu = (1 + g * np.exp(-1j * phi)) / 2
    nu = (1 - g * np.exp(1j * phi)) / 2
    y = mu * x + nu * np.conj(x)

    # DC offset (relative to RMS = 1)
    y = y + dc_mag * np.exp(1j * dc_ph)

    # PA nonlinearity (Rapp AM/AM)
    a_sat = 10 ** (ibo_db / 20)
    y = rapp(y, a_sat, dev["pa_smoothness"])

    # CFO, phase noise (Wiener), random initial carrier phase
    n = np.arange(len(y))
    cfo_hz = cfo_ppm * 1e-6 * FC
    pn_std = np.sqrt(2 * np.pi * dev["pn_linewidth_hz"] / FS)
    pn = np.cumsum(rng.normal(0, pn_std, len(y)))
    y = y * np.exp(1j * (2 * np.pi * cfo_hz * n / FS + pn + phase0))

    used = {"cfo_hz": float(cfo_hz), "iq_gain_db": float(g_db),
            "iq_phase_deg": float(ph_deg), "dc_rel_mag": float(dc_mag),
            "dc_phase_rad": float(dc_ph), "pa_ibo_db": float(ibo_db),
            "phase0_rad": float(phase0)}
    return y, used


def stratified_split(y, n_dev, rng, frac=(0.70, 0.15, 0.15)):
    tr, va, te = [], [], []
    for d in range(n_dev):
        idx = np.flatnonzero(y == d)
        idx = idx[rng.permutation(len(idx))]
        n_tr = int(round(frac[0] * len(idx)))
        n_va = int(round(frac[1] * len(idx)))
        tr += idx[:n_tr].tolist()
        va += idx[n_tr:n_tr + n_va].tolist()
        te += idx[n_tr + n_va:].tolist()
    return {"train": sorted(tr), "val": sorted(va), "test": sorted(te)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rq4_dataset")
    ap.add_argument("--devices", type=int, default=10)
    ap.add_argument("--packets", type=int, default=500, help="packets per device")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # Separate, fixed random streams so device draws do not change when the
    # number of packets changes.
    ss = np.random.SeedSequence(args.seed)
    rng_dev, rng_pkt, rng_split = [np.random.default_rng(s) for s in ss.spawn(3)]
    config.seed = args.seed  # Sionna bits and AWGN

    rg, rg_mapper, ofdm_mod = build_payload_chain()
    preamble = build_preamble()
    source = BinarySource()
    mappers = {"QPSK": Mapper("qam", 2), "16QAM": Mapper("qam", 4)}
    awgn = AWGN()

    devices = draw_devices(args.devices, rng_dev)
    n_total = args.devices * args.packets
    y = np.repeat(np.arange(args.devices, dtype=np.int64), args.packets)
    n_samp = len(preamble) + N_PAYLOAD_SYM * (FFT + CP)  # 320 + 800 = 1120
    X = np.zeros([n_total, n_samp, 2], dtype=np.float32)
    per_packet = []

    snr_db = rng_pkt.uniform(*SNR_RANGE_DB, n_total)
    mod_choice = rng_pkt.integers(0, 2, n_total)  # 0 = QPSK, 1 = 16QAM

    for start in range(0, n_total, args.batch):
        stop = min(start + args.batch, n_total)
        b = stop - start
        # --- Sionna: bits -> QAM -> resource grid -> OFDM time signal
        payload = {}
        for name, m in mappers.items():
            k = m.constellation.num_bits_per_symbol
            bits = source([b, 1, 1, rg.num_data_symbols * k])
            grid = rg_mapper(m(bits))                    # [b,1,1,10,64]
            payload[name] = ofdm_mod(grid)[:, 0, 0].numpy()  # [b, 800]
        clean = np.where(mod_choice[start:stop, None] == 0,
                         payload["QPSK"], payload["16QAM"])
        clean = np.concatenate([np.broadcast_to(preamble, (b, 320)), clean], 1)
        clean = clean.astype(np.complex128)
        clean /= np.sqrt(np.mean(np.abs(clean) ** 2, axis=1, keepdims=True))

        # --- Hardware impairments (per device, per packet)
        imp = np.zeros_like(clean)
        for i in range(b):
            gi = start + i
            imp[i], used = apply_impairments(clean[i], devices[y[gi]], rng_pkt)
            used.update({"index": gi, "device_id": int(y[gi]),
                         "snr_db": float(snr_db[gi]),
                         "modulation": "QPSK" if mod_choice[gi] == 0 else "16QAM"})
            per_packet.append(used)
        imp /= np.sqrt(np.mean(np.abs(imp) ** 2, axis=1, keepdims=True))

        # --- Sionna AWGN, noise power per packet from SNR
        no = torch.tensor(10 ** (-snr_db[start:stop] / 10), dtype=torch.float32)
        rx = awgn(torch.tensor(imp, dtype=torch.complex64), no).numpy()
        X[start:stop, :, 0] = rx.real
        X[start:stop, :, 1] = rx.imag
        print(f"  packets {stop}/{n_total}  ({time.time() - t0:.1f} s)")

    part = stratified_split(y, args.devices, rng_split)
    tr = np.array(part["train"])
    stats = {"mean": X[tr].reshape(-1, 2).mean(0).astype(float).tolist(),
             "std": X[tr].reshape(-1, 2).std(0).astype(float).tolist(),
             "channels": ["I", "Q"], "computed_on": "train packets only",
             "num_train_packets": int(len(tr))}

    meta = {
        "description": "RQ4 synthetic OFDM RF fingerprinting dataset (Sionna)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "versions": {"sionna": sionna.__version__, "torch": torch.__version__,
                     "numpy": np.__version__},
        "signal": {
            "standard": "802.11a/g-style OFDM (legacy preamble + payload, no SIGNAL field)",
            "sample_rate_hz": FS, "fft_size": FFT, "cyclic_prefix": CP,
            "subcarrier_spacing_hz": SCS, "used_subcarriers": 52,
            "data_subcarriers": 48, "pilot_subcarriers": PILOT_SC,
            "guard_carriers": [6, 5], "dc_null": True,
            "preamble_samples": 320, "payload_ofdm_symbols": N_PAYLOAD_SYM,
            "samples_per_packet": n_samp, "modulations": ["QPSK", "16QAM"],
            "carrier_for_ppm_hz": FC,
            "power_normalisation": "unit average power per packet after impairments, before AWGN",
            "layout": "X[packet, sample, 0] = I, X[packet, sample, 1] = Q",
        },
        "channel": {"type": "AWGN", "snr_db_range": list(SNR_RANGE_DB),
                    "snr_definition": "signal power / noise power per complex sample"},
        "impairment_model": {
            "order": ["IQ imbalance (y = mu*x + nu*conj(x))", "DC offset",
                      "Rapp PA (AM/AM)", "CFO + Wiener phase noise + random carrier phase"],
            "device_ranges_uniform": DEVICE_RANGES,
            "per_packet_jitter_std": JITTER_STD,
        },
        "num_devices": args.devices, "packets_per_device": args.packets,
        "num_packets": n_total,
        "split": {"train": len(part["train"]), "val": len(part["val"]),
                  "test": len(part["test"]), "method": "by packet, stratified per device"},
        "devices": devices,
        "packets": per_packet,
    }

    np.save(os.path.join(args.out, "X.npy"), X)
    np.save(os.path.join(args.out, "y.npy"), y)
    with open(os.path.join(args.out, "partition.json"), "w") as f:
        json.dump(part, f)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Saved {n_total} packets x {n_samp} samples to {args.out}/ "
          f"in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
