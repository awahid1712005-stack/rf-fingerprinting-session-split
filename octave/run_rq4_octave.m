% RQ4 dataset in GNU Octave, in the style of Figure 2 of Jian et al. (2020).
% Run this file from the folder that holds the code: type  run_rq4_octave

% ----- 1) Quick test: 3 short sessions (about a minute) -----
cfg = rq4_config();
cfg.outDir            = 'rq4_octave_test';
cfg.numSessions       = 3;
cfg.split             = [1 1 1];
cfg.packetsPerSession = 20;
out = rq4_make_dataset(cfg);
% Look at rq4_octave_test/figures/capture_session01.png: it should look
% like the "WiFi signals" panel of the paper's Figure 2.

% ----- 2) Full dataset: 20 sessions x 100 packets per device -----
% Delete the "return" line below when the quick test looks right.
return
cfg = rq4_config();
out = rq4_make_dataset(cfg);
