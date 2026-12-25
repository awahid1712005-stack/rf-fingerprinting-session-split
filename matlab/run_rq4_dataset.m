%% RQ4 dataset in MATLAB, in the style of Figure 2 of Jian et al. (2020)
% Run one section at a time (Ctrl+Enter). Needs MATLAB R2026a or newer with
% WLAN Toolbox, Wireless Network Toolbox, Communications Toolbox and
% Signal Processing Toolbox.

%% 1) Quick test: 3 short sessions (a few minutes)
cfg = rq4_config();
cfg.outDir      = "rq4_matlab_test";
cfg.numSessions = 3;
cfg.split       = [1 1 1];
cfg.sessionTime = 0.05;
out = rq4_make_dataset(cfg);
% Open rq4_matlab_test/figures/capture_session01.png. It should look like
% the "WiFi signals" panel of the paper's Figure 2.

%% 2) Full dataset: 20 sessions x 0.3 s (expect roughly 1-2 hours)
cfg = rq4_config();
out = rq4_make_dataset(cfg);

%% 3) Slicing example (paper Figure 2, step 3)
d = load(fullfile(cfg.outDir, "rq4_dataset.mat"), "X", "y");
pkt = complex(double(d.X(1, :, 1)), double(d.X(1, :, 2))).';
S = rq4_slice(pkt, cfg.sliceLength, cfg.sliceStride);
fprintf("Packet 1 (device %d) gives %d slices of %d samples\n", d.y(1), size(S, 1), cfg.sliceLength);
