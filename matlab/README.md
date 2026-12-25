# RQ4 dataset in MATLAB (Figure 2 of Jian et al. 2020)

This code builds the RQ4 RF fingerprinting dataset with MATLAB's WLAN system-level simulator. It follows the pipeline in Figure 2 of the reference paper (Jian et al., "Deep Learning for RF Fingerprinting: A Massive Experimental Study", IEEE IoT Magazine, 2020).

| Paper, Figure 2 | This code |
|---|---|
| WiFi signals (raw recording, each transmission boxed in time and frequency) | A WiFi network with APs and STAs on channels 1, 6 and 11 runs in `wirelessNetworkSimulator`. A sniffer node records the raw IQ over 100 MHz with `wirelessIQLogger`. Every transmission is logged with its device, start time, duration and channel. |
| Band filtering | `rq4_band_filter.m` shifts the device's 20 MHz channel to 0 Hz, low-pass filters it and resamples it to 20 MS/s. |
| Partial equalization | `rq4_partial_equalize.m` estimates CFO from the L-STF and L-LTF, removes it, estimates the channel from the L-LTF, equalizes with a 64-tap MMSE filter and then puts the CFO back. |
| Slicing | `rq4_slice.m` cuts 198-sample windows. The training loader normally does this step. |
| Classifier | The existing CNN and feature models. |

## Device fingerprints

`wlanNode` has no RF impairment settings, so every simulated WiFi device is an ideal radio. `RQ4FingerprintChannel.m` is a custom channel, added with `addChannelModel`, that gives each device its own fingerprint. For every packet it:

1. Applies the sending radio's impairments in the same order as the Sionna dataset: IQ imbalance, DC offset, Rapp PA, then CFO with phase noise. The impairments are drawn once per packet, so every receiver sees the same waveform.
2. Passes the packet through a multipath channel for that link. The channel uses an exponential delay profile with an RMS delay spread of 20–100 ns.
3. Applies path loss. Packets to the sniffer get a loss that puts them at the session's target SNR (5–30 dB).

The radio model is the same identical-model spread as the Sionna v4 dataset. The values are assumptions until the SDR datasheet is available.

| Parameter | Unit-to-unit spread | Session drift (std) | Per-packet jitter (std) |
|---|---|---|---|
| CFO | uniform ±10 ppm | 0.5 ppm | 0.2 ppm |
| IQ gain imbalance | normal, std 0.3 dB | 0.03 dB | 0.02 dB |
| IQ phase imbalance | normal, std 1.5° | 0.2° | 0.2° |
| DC offset | uniform 0.5–4 % of RMS | 0.2 % | 0.2 % (phase 0.05 rad) |
| Rapp PA smoothness p | normal, mean 2.5, std 0.25 | – | – |
| PA input back-off | normal, mean 7 dB, std 0.5 dB | 0.2 dB | 0.1 dB |
| Phase-noise linewidth | lognormal, median 10 Hz | – | – |

## Requirements

- MATLAB R2026a or newer, because `wirelessIQLogger` was introduced in R2026a.
- WLAN Toolbox, Wireless Network Toolbox, Communications Toolbox and Signal Processing Toolbox.

Type `ver` in MATLAB to check. `rq4_make_dataset` stops with a clear message if anything is missing.

## How to run

Open `run_rq4_dataset.m` and run one section at a time:

1. **Quick test**: 3 sessions of 50 ms each. This takes a few minutes. Open `rq4_matlab_test/figures/capture_session01.png`. It should look like the WiFi panel of the paper's Figure 2.
2. **Full dataset**: 20 sessions of 0.3 s each. Expect roughly 1–2 hours, since every frame is a real waveform.
3. **Slicing example**.

To use the dataset with the PyTorch code, run `python mat_to_npy.py rq4_matlab_dataset`. This writes `X.npy`, `y.npy` and the other arrays in the same layout as the Sionna dataset.

## What one session is

A session is one simulation run. In each session:

- Each of the 10 devices is placed at random in a 20 × 20 m room and assigned at random to channel 1, 6 or 11.
- Each device sends 100-byte packets at about 500 packets/s to the AP on its channel, as 802.11a/g (Non-HT) frames at 24 Mbps.
- Each device gets its own SNR at the sniffer, a new multipath channel and a small drift of its fingerprint.
- In training sessions, every packet to the sniffer gets a new multipath channel. This is "fix 1" from the Sionna work. Set `cfg.newChannelEveryTrainPacket = false` to turn it off.

The split is by session, as in the Sionna dataset: 14 train, 4 validation and 2 test sessions. No session appears in two subsets.

## Outputs (in `cfg.outDir`)

| File | Contents |
|---|---|
| `rq4_dataset.mat` (v7.3) | `X`: packets × 1120 × 2 (I, Q), after band filtering and partial equalization, unit power. `y`: device ID 0–9. `session`, `split_id` (0 train, 1 val, 2 test), `snr_db` (estimated from the L-LTF), `cfo_true_hz`, `cfo_est_hz`, `channel`. `tx_iq`, `tx_offset`, `tx_length`: every full-length packet (the crop in `X` is the first 1,120 samples). `stats`: I/Q mean and std from training packets only. |
| `packets.csv` | One row per packet in `X`, in the same order, with the true impairment values. |
| `annotations.csv` | Every transmission the sniffer recorded, including AP frames and dropped packets. This is the metadata for the raw captures. |
| `captures/session_01.mat`, `session_02.mat` | Raw IQ logger files (`Fs`, `Metadata`, `Waveform`). Only the first `cfg.keepCaptures` are kept because each is about 240 MB. |
| `radios.csv`, `sessions.csv` | Radio fingerprints, and each radio's channel, SNR and drift in every session. |
| `partition.json`, `stats.json`, `meta.json` | Same format as the Sionna dataset. |
| `figures/capture_session01.png` | Spectrogram of the capture with every packet boxed, like the paper's Figure 2. Black boxes are device packets (green line = start, red line = end). Grey dashed boxes are AP acknowledgements. |

A packet is dropped if it overlaps another packet on the same channel (a collision), runs past the start or end of the capture, or cannot be found by the receiver. The summary printed at the end gives the counts.

## Checks on the first run

- **Wideband check**: before the sessions start, the code runs a 20 ms test to confirm the IQ logger records channels other than its own. If it does not, every device is moved to channel 6 and a warning is printed. The dataset is still valid, but the capture shows one channel instead of three.
- **Capture timing**: the code checks that the logged IQ lines up with the transmission times and corrects any offset. It prints a line only if it finds one.
- **Summary**: the median CFO error per device should be well under 2 kHz (smaller at high SNR), and mean SNR should fall inside 5–30 dB.

## If something goes wrong

- **Error about the sniffer not being associated**: in `rq4_run_session.m`, change the sniffer's `Mode="STA"` to `Mode="AP"`. An AP with no stations and no beacons never transmits.
- **Many packets "not found by the receiver"**: the simulator may skip packets below the sniffer's receive threshold. Raise the lower end of `cfg.snrRangeDB` (for example to 12).
- **Out of memory**: lower `cfg.captureRate` to 80e6 or `cfg.sessionTime` to 0.15. Check that channels 1 and 11 still fit inside the capture band.

## Assumptions and limits

- The code was written against the R2026a/R2026b documentation without access to MATLAB, so the first run may need small fixes. The signal-processing steps (band filtering, partial equalization, index alignment) were checked separately in a numerical model.
- Sample clock offset is not modelled, so partial equalization re-applies the CFO only. Set `cfg.reapplyCFO = false` to remove the CFO instead, as in the Sionna v4 receiver.
- Attack sets (unknown device, CFO-matched spoofer, replay) are not generated yet.
