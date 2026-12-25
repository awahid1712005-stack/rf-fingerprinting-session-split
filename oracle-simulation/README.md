# ORACLE-Style Simulated WiFi Dataset (GNU Octave)

A plain GNU Octave simulation in the style of the ORACLE paper: Sankhe et al.,
"ORACLE: Optimized Radio clAssification through Convolutional neuraL nEtworks",
IEEE INFOCOM 2019. It needs no packages or toolboxes.

Everything is simulated. None of it is the paper's own recorded data.

## What it does

- Builds 16 radios of the same model (the paper used 16 USRP X310 radios), each with its
  own small hardware flaws, sampled at 5 MHz around 2.45 GHz
- Transmits 802.11a/g-style OFDM frames through a short multipath channel and adds noise
  at the paper's SNR levels (20, 25 and 30 dB)
- Adds the flaw ORACLE introduces on purpose: one IQ imbalance level per radio, set by its
  image rejection ratio (IMRR), 16 levels from -13.5 to -21 dB, 0.5 dB apart
- Saves two datasets of 128-sample windows, like the paper:
  - `raw/`: raw IQ samples (paper, Section IV)
  - `symbols/`: demodulated symbols with the added flaw (paper, Sections V and VI)
- Recreates the paper's Figures 1, 2, 9 and 12, plus a spectrogram of three radios

Values the paper states are marked "paper" in `oracle_simulate.m`. Values the paper does
not give are marked "ours".

## Figures

| | |
|---|---|
| ![16-QAM under three hardware flaws](figures/fig1_flaws.png) | ![IQ imbalance as image rejection ratio](figures/fig2_imrr.png) |
| Figure 1: 16-QAM constellations under three hardware flaws | Figure 2: IQ imbalance and its image rejection ratio |
| ![Same flaw, same pattern](figures/fig9_patterns.png) | ![Pattern under added noise](figures/fig12_noise.png) |
| Figure 9: the same flaw gives the same pattern | Figure 12: how much noise the pattern can take |

![Spectrogram of three radios](figures/recording.png)

## How to run

In GNU Octave, from this folder:

```octave
oracle_simulate            % figures and a dataset about 1/100 of the paper's size
oracle_simulate('figures') % only the figures
oracle_simulate('data')    % only the dataset
oracle_simulate('paper')   % dataset at the paper's size (about 11 GB of disk)
oracle_view                % open the figures, the radio table and the data of radio 0
oracle_view(5)             % the same for radio 5 (0 to 15)
```

Output goes to a new `oracle_dataset/` folder: `radios.csv` (each radio's flaws),
`raw/` and `symbols/` (`X.npy`, `y.npy`, `partition.json`, `stats.json`), and `figures/`.
The `.npy` files load directly in NumPy and PyTorch. The generated data is not stored in
this repository because the script rebuilds it from a fixed seed.
