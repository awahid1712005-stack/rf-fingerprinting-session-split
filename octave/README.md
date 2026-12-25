# RQ4 dataset in GNU Octave (Figure 2 of Jian et al. 2020)

This code builds the RQ4 RF fingerprinting dataset in GNU Octave and follows the pipeline in Figure 2 of the reference paper. It runs in plain Octave, with no packages or toolboxes, and it was tested in Octave 8.4.

| Paper, Figure 2 | This code |
|---|---|
| WiFi signals: a raw wideband recording with each transmission boxed | `rq4_schedule.m` and `rq4_build_capture.m`. Ten devices on 2.4 GHz channels 1, 6 and 11 send 802.11a/g packets, and the access point on each channel answers with ACKs. A sniffer records 80 MHz of spectrum centred on channel 6. Every transmission is listed with its device, start time and channel. |
| Band filtering | `rq4_band_filter.m` shifts the packet's 20 MHz channel to 0 Hz, low-pass filters it and resamples it to 20 MS/s. |
| Partial equalization | `rq4_partial_equalize.m` estimates the CFO from the L-STF and L-LTF and removes it, estimates the channel from the L-LTF, equalizes with a 64-tap MMSE filter, and then puts the CFO back. |
| Slicing | `rq4_slice.m` cuts the packet into 198-sample windows. The training loader normally does this step. |
| Classifier | The existing CNN and feature models. |

## How to run

1. Unzip the folder and open Octave.
2. In the Octave file browser, go into the folder that contains `run_rq4_octave.m`. You can also type `cd` and the folder path in the Command Window.
3. **Quick test:** type `run_rq4_octave` in the Command Window. It runs 3 short sessions in about a minute. Open `rq4_octave_test/figures/capture_session01.png` to check the result.
4. **Full dataset:** type these two lines in the Command Window:
   ```
   cfg = rq4_config();
   out = rq4_make_dataset(cfg);
   ```
   On the test machine this took about 5 minutes and wrote about 220 MB to `rq4_octave_dataset`.

To change a setting, edit the field before the run, for example `cfg.packetsPerSession = 150;`. `rq4_config.m` lists every setting with a comment.

## Outputs (in `cfg.outDir`)

These files use the same layout as the Sionna dataset, so the PyTorch code can load them directly with `numpy.load`. No conversion step is needed.

| File | Contents |
|---|---|
| `X.npy` | float32 array, packets × 1120 × 2 (I, Q), taken after band filtering and partial equalization, at unit power |
| `y.npy` | device ID, 0–9 |
| `session.npy`, `split_id.npy` | session number; split_id is 0 for train, 1 for val, 2 for test |
| `snr_db.npy`, `cfo_true_hz.npy`, `cfo_est_hz.npy`, `channel.npy` | SNR estimated from the L-LTF, the true and estimated CFO, and the WiFi channel |
| `partition.json`, `stats.json` | the split by packet index, and I/Q mean and std from training packets only |
| `packets.csv` | one row per packet in `X`, with the true impairment values |
| `annotations.csv` | every transmission in every recording, including ACKs. This is the metadata of the raw recordings. |
| `sessions.csv`, `radios.csv`, `meta.json` | each radio's channel, SNR and drift per session; the radio fingerprints; all settings |
| `captures/session_01_iq.npy` and `captures/session_01_annotations.csv` | the raw 80 MS/s recording of session 1 (complex64) and its transmission list |
| `figures/capture_session01.png` | a spectrogram of the recording with every packet boxed, like the paper's WiFi panel |

## Sessions and split

A session is one recording. In each session:

- The 10 devices are spread evenly over channels 1, 6 and 11 in random order.
- Each device sends 100 packets of 1,360 samples each: the preamble, L-SIG and 12 data symbols, which is a 100-byte packet at 24 Mbps with 16-QAM.
- Each device gets its own SNR (Signal-to-Noise Ratio) centre between 5 and 30 dB, with ±2 dB per packet.
- Each device gets its own multipath channel, with an RMS (root mean square) delay spread of 20–100 ns.
- Each device's fingerprint drifts slightly between sessions.

In training sessions, every packet gets a new multipath channel. This is fix 1 from the Sionna work. The split is by session: 14 train, 4 validation and 2 test sessions, so 14,000, 4,000 and 2,000 packets.

## Device fingerprints

The radio model is the same identical-model spread as the Sionna v4 dataset. These values are assumed until the SDR datasheet is available. The impairments are applied in this order: IQ imbalance, DC offset, Rapp PA, then CFO with phase noise.

| Parameter | Unit-to-unit spread | Session drift (std) | Per-packet jitter (std) |
|---|---|---|---|
| CFO | uniform ±10 ppm | 0.5 ppm | 0.2 ppm |
| IQ gain imbalance | normal, std 0.3 dB | 0.03 dB | 0.02 dB |
| IQ phase imbalance | normal, std 1.5° | 0.2° | 0.2° |
| DC offset | uniform 0.5–4 % of RMS | 0.2 % | 0.2 % (phase 0.05 rad) |
| Rapp PA smoothness p | normal, mean 2.5, std 0.25 | – | – |
| PA input back-off | normal, mean 7 dB, std 0.5 dB | 0.2 dB | 0.1 dB |
| Phase-noise linewidth | lognormal, median 10 Hz | – | – |

## Results of the test run (full default build)

- 20,000 of 20,000 device packets were kept.
- The estimated SNR was within about 1 dB of the true SNR.
- The median CFO error was about 0.5 kHz above 20 dB SNR, 0.85 kHz at 10–20 dB and 2.3 kHz below 10 dB.

## How this differs from the MATLAB version

- **No MATLAB network simulator or IQ logger.** The MATLAB version used `wirelessNetworkSimulator` and `wirelessIQLogger` (MATLAB R2026a or newer, with WLAN Toolbox and Wireless Network Toolbox). Octave has neither, so this version makes its own 802.11a/g waveforms, its own channel-access timing and its own recording.
- **Simpler channel access.** Each channel uses a simple CSMA/CA model: random backoff, DIFS, data packet, SIFS, ACK. Collisions are not modelled.
- **Random payload bits.** The payload is not channel-coded. This does not change how the waveform looks, and the preamble and pilots follow the 802.11a standard.
