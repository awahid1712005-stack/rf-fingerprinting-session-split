# RF Fingerprinting with a Session-Split Dataset

Radio frequency (RF) fingerprinting identifies a transmitter from the tiny hardware
imperfections in its signal, such as carrier frequency offset (CFO), IQ (in-phase and
quadrature) imbalance, DC offset and power amplifier nonlinearity. This repository
studies how well a deep learning classifier does this when it is tested on
**recording sessions it has never seen**, rather than on random packets from the same
sessions it was trained on.

It contains:

1. A **PyTorch port of the baseline convolutional neural network (CNN)** from
   Jian et al., "Deep Learning for RF Fingerprinting: A Massive Experimental Study",
   IEEE Internet of Things Magazine, 2020 (`rq4_model.py`).
2. A **session-split synthetic dataset generator** built on Sionna 2.2
   (`generate_rq4_dataset_v2.py`), with open-set and spoofing test sets.
3. Training and evaluation scripts, and the saved results of the v4 experiment.

## Why split by session?

If training and test packets come from the same session, they share the same channel,
SNR (signal-to-noise ratio) and device temperature. A classifier can then score well by
learning the session instead of the device. Splitting by session forces the model to
rely on the device's own impairments, which is the realistic setting for deployment.

## Dataset

- 10 known transmitters of the same radio model, with small unit-to-unit spread
  in CFO, IQ gain and phase imbalance, DC offset and power amplifier back-off
- 802.11a/g-style OFDM (orthogonal frequency-division multiplexing) packets at 20 MHz:
  320-sample preamble plus 10 payload symbols (1,120 IQ samples)
- Each session has its own static 3GPP TDL-B or TDL-C multipath channel
  (20 to 100 ns delay spread), its own SNR level and a small drift in device impairments
- Receiver front end: classical CFO estimation from the short and long training fields,
  CFO correction and automatic gain control (AGC)
- Split **by session**: v4 has 21,000 training packets (14 sessions per device),
  6,000 validation packets (4 sessions per device) and 3,000 test packets
- Attack test sets, each 1,000 packets from 5 rogue devices never seen in training:
  - `unknown`: a rogue claims a random known identity
  - `spoof_smart`: a rogue pre-compensates its CFO to match the target
  - `spoof_replay`: a rogue records a target packet and re-transmits it

The generator is fully seeded (`--seed 2026` by default), so the commands below rebuild
the exact dataset used for the results. The generated `.npy` files are not stored in
this repository.

## Model

Five convolutional blocks (Conv1d 7 → Conv1d 5 → optional batch normalisation → ReLU →
max-pool), 128 filters, then dense layers of 256 and 128 units. The input is a 198-sample
IQ slice of shape (2, 198). A packet decision averages the probabilities of 8 slices.
Training uses Adam with a 1e-3 learning rate and cosine decay over 30 epochs, keeping the
epoch with the best validation accuracy.

## Baseline: the model learns the channel

With the generator's default settings, every packet in a session goes through the same
static multipath channel, and the receiver does not equalise it. The baseline CNN then
reaches **99.8% training accuracy but only 15.6% on unseen test sessions**, barely above
the 10% chance level. It has learned to recognise each session's channel, not the
transmitter's hardware. `eval_v2.py` also reports a "session purity" score for this
reason: values near 1 mean the model gives almost every packet of a session the same
label, whatever device sent it.

Reproduce the baseline (default flags: one channel per session, no equalisation):

```bash
python generate_rq4_dataset_v2.py --out rq4_dataset_v2
python train_baseline.py --data rq4_dataset_v2 --save model_A.pt
python eval_v2.py --data rq4_dataset_v2 --model model_A.pt --out results_A.json
```

The log of this baseline run was not kept, so the commands above are the way to check it.

**The fix** has two parts, one in training data and one in the receiver:

- `--train-channel per_packet` gives every training packet its own random multipath
  channel. The channel no longer stays fixed within a session, so it stops being a useful
  shortcut and the model has to use the device impairments instead.
- `--equalize` adds a classical step at the receiver: it estimates the channel from the
  802.11 Long Training Field (LTF) and removes it with minimum mean square error (MMSE)
  equalisation before the packet reaches the CNN.

Test packets and attack packets are generated identically in both cases. Only the training
channel and the receiver change. Together with batch normalisation, a cosine learning-rate
schedule and more training sessions (v4), accuracy on unseen sessions rises from 15.6% to
56.8% per packet.

## Results (v4, unseen test sessions, chance = 10%)

| Metric | Accuracy |
|---|---|
| Per packet, all SNRs | **56.8%** |
| Per packet, 0 to 10 dB / 10 to 20 dB / 20 to 30 dB | 16% / 56% / 85% |
| 5 packets combined | 67.3% |
| 10 packets combined | 70.7% |
| 5 packets combined, 20 to 30 dB | 98% |
| 10 packets combined, 20 to 30 dB | **100%** |

"Packets combined" sums the class probabilities of N consecutive packets from the same
test session before deciding. Those packets share a session, so they are not fully independent.

Attack packets accepted as the identity they claim (lower is better for security):

| Attack | Accepted |
|---|---|
| Unknown device | 5.3% |
| Smart CFO spoof | 2.9% |
| Replay | 26.5% |

This is the share of attack packets for which the closed-set classifier outputs the claimed
identity. `eval_v2.py` now also computes the equal error rate (EER) for each attack set,
using the probability given to the claimed identity as the score. EER figures will be added
here after the v4 model is retrained, because the trained weights from the original run were not kept.

Findings:

- Accuracy depends strongly on how far a device is from the nominal radio. Device 3
  (1.9 standard deviations away) is recognised 95% of the time, while device 0
  (0.2 standard deviations away) is recognised only 36%.
- Device 8 (12%) is mostly confused with devices 5 and 7. All three have the lowest DC offset.
- Replay attacks are the hardest, because the replayed packet still carries the target's fingerprint.
- Validation accuracy fluctuates between epochs (see `results/log_B_v4.txt`), which is why
  the best epoch is selected by validation accuracy (epoch 23, 50.9%).

## Other dataset builders

The same session-split idea is also implemented outside Sionna, closer to how real
RF fingerprinting datasets are recorded:

| Folder | What it builds | Needs |
|---|---|---|
| [`matlab/`](matlab) | The pipeline of Figure 2 in Jian et al. 2020: a simulated WiFi network on channels 1, 6 and 11, a wideband sniffer recording, band filtering, partial equalisation (CFO correction) and slicing. Each device gets its own fingerprint through a custom channel model. Includes `mat_to_npy.py` to convert the output for the PyTorch code | MATLAB R2026a with WLAN, Wireless Network, Communications and Signal Processing Toolboxes |
| [`octave/`](octave) | The same pipeline written from scratch: 10 devices, an 80 MHz recording with every packet annotated, session split, and NumPy output | GNU Octave 8.4, no packages |
| [`oracle-simulation/`](oracle-simulation) | A simulated dataset in the style of the ORACLE paper (Sankhe et al., INFOCOM 2019): 16 identical-model radios with deliberately added IQ imbalance, raw-IQ and demodulated-symbol datasets, and the paper's Figures 1, 2, 9 and 12 | GNU Octave, no packages |

![Octave capture: wideband spectrogram with every packet boxed](docs/figures/octave_capture_session01.png)

*Spectrogram of one simulated session from the Octave builder. Every device packet is boxed, as in Figure 2 of Jian et al. 2020.*

## How to run

```bash
pip install -r requirements.txt

# 1. Build the dataset (v3 base set, extra training sessions, then merge into v4).
#    --train-channel per_packet and --equalize are the fix explained above.
python generate_rq4_dataset_v2.py --out rq4_dataset_v3_ppc_eq --train-channel per_packet --equalize
python generate_rq4_dataset_v2.py --out rq4_extra_2027 --stream-seed 2027 --split-sessions 8,2,0 --rogues 0 --train-channel per_packet --equalize
python merge_datasets.py --base rq4_dataset_v3_ppc_eq --extra rq4_extra_2027 --out rq4_dataset_v4

# 2. Train
python train_baseline.py --data rq4_dataset_v4 --slices 3 --batch-norm --lr 1e-3 --lr-schedule cosine \
    --epochs 30 --patience 30 --monitor val_acc --max-start 122 --save model_B_v4.pt

# 3. Evaluate
python eval_v2.py --data rq4_dataset_v4 --model model_B_v4.pt --batch-norm --max-start 122 --out results_B_v4.json
python eval_multiburst.py --data rq4_dataset_v4 --model model_B_v4.pt --batch-norm --max-start 122 --out multiburst_B_v4.json
```

## Files

| File | Purpose |
|---|---|
| `generate_rq4_dataset.py` | Version 1 generator. It also defines the shared OFDM constants that version 2 imports |
| `generate_rq4_dataset_v2.py` | Session-split dataset generator with attack sets |
| `merge_datasets.py` | Adds extra training sessions to an existing dataset |
| `rq4_model.py` | PyTorch baseline CNN |
| `rq4_data.py` | Dataset loading, random slicing and probability averaging |
| `train_baseline.py` | Training loop |
| `eval_v2.py` | Per-packet, per-SNR and per-device accuracy, confusion matrix, session purity, attack acceptance and EER |
| `eval_multiburst.py` | Accuracy when several packets are combined |
| `results/` | v4 results and training log, plus an earlier long run on v3 data |
| `matlab/`, `octave/`, `oracle-simulation/` | Dataset builders in MATLAB and GNU Octave (see above), each with its own README |
| `docs/figures/` | Figures used in this README |

## Next steps

- Open-set rejection with a confidence threshold instead of closed-set classification
- Defences against replay attacks
- Validation on real captures from software-defined radios (SDRs)

## License

MIT. See [LICENSE](LICENSE).
