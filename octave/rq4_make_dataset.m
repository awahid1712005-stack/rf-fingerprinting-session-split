function out = rq4_make_dataset(cfg)
%RQ4_MAKE_DATASET  Build the RQ4 RF fingerprinting dataset in GNU Octave,
%   following Figure 2 of Jian et al. (2020). No packages are needed.
%
%   Paper Figure 2          This code
%   --------------          ---------
%   WiFi signals            rq4_schedule + rq4_build_capture: devices on channels
%                           1, 6 and 11 send 802.11a/g packets (with ACKs from
%                           their access points); a sniffer records 80 MHz of
%                           spectrum. Every transmission is listed with its
%                           device, time and channel (the boxes in the figure).
%   Band filtering          rq4_band_filter
%   Partial equalization    rq4_partial_equalize
%   Slicing                 rq4_slice (normally done by the training loader)
%   Classifier              the CNN / feature models
%
%   Each radio has its own hardware fingerprint (rq4_apply_fingerprint):
%   CFO, IQ imbalance, DC offset, PA nonlinearity and phase noise.

if nargin < 1
    cfg = rq4_config();
end
if sum(cfg.split) ~= cfg.numSessions
    error('sum(cfg.split) must equal cfg.numSessions');
end
if mod(cfg.captureRate, 20e6) ~= 0
    error('cfg.captureRate must be a multiple of 20e6');
end
fc  = 2407e6 + 5e6*cfg.channels;
fc0 = 2407e6 + 5e6*cfg.captureChannel;
if any(abs(fc - fc0) + 10e6 > cfg.captureRate/2)
    error('Some channels fall outside the recording bandwidth; raise cfg.captureRate');
end
tStart = tic;
capDir = fullfile(cfg.outDir, 'captures');
figDir = fullfile(cfg.outDir, 'figures');
dirs = {cfg.outDir, capDir, figDir};
for i = 1:numel(dirs)
    if ~exist(dirs{i}, 'dir'), mkdir(dirs{i}); end
end

% 1) radios: drawn once from the seed, the same in every session
rand('state', cfg.seed);  randn('state', cfg.seed);
radios = rq4_draw_radios(cfg);
o = rq4_ofdm();
h = rq4_lowpass(cfg.captureRate, 10e6, 16*round(cfg.captureRate/20e6));   % 20 MHz channel filter

% 2) sessions
splitNames = [repmat({'train'}, 1, cfg.split(1)), repmat({'val'}, 1, cfg.split(2)), ...
              repmat({'test'}, 1, cfg.split(3))];
splitIds = [zeros(1, cfg.split(1)), ones(1, cfg.split(2)), 2*ones(1, cfg.split(3))];
Xs = cell(cfg.numSessions, 1);
P  = cell(cfg.numSessions, 1);     % per-packet metadata rows
A  = cell(cfg.numSessions, 1);     % annotation rows (every transmission)
S  = cell(cfg.numSessions, 1);     % session rows (every radio)
for s = 1:cfg.numSessions
    tSess = tic;
    sess = rq4_draw_session(cfg, radios, s, splitNames{s});
    tx = rq4_schedule(cfg, sess);
    [cap, ann] = rq4_build_capture(cfg, radios, sess, tx, o, h);
    ann.session = s;

    % band filtering + partial equalization of every device packet
    todo = find(~ann.isAck);
    X = zeros(numel(todo), cfg.cropLength, 2, 'single');
    meta = nan(numel(todo), 16);
    kept = false(numel(ann.start), 1);
    nKeep = 0;
    D = round(cfg.captureRate/20e6);
    for i = 1:numel(todo)
        k = todo(i);
        fcK = 2407e6 + 5e6*ann.channel(k);
        [seg, s0] = rq4_band_filter(cap, cfg.captureRate, fc0, ann.startSample(k), ...
                                    ann.len20(k)*D, fcK, cfg.guardSamples, h);
        [pkt, q] = rq4_partial_equalize(seg, s0, ann.len20(k), cfg, o);
        if ~q.ok || numel(pkt) < cfg.cropLength
            continue
        end
        nKeep = nKeep + 1;
        X(nKeep, :, 1) = real(pkt(1:cfg.cropLength));
        X(nKeep, :, 2) = imag(pkt(1:cfg.cropLength));
        kept(k) = true;
        meta(nKeep, :) = [s, splitIds(s), ann.device(k) - 1, ann.channel(k), ann.start(k), ...
            ann.startSample(k), ann.snrTargetDB(k), q.snrEstDB, ann.cfoTrueHz(k), q.cfoEstHz, ...
            ann.iqGainDB(k), ann.iqPhaseDeg(k), ann.dcMag(k), ann.iboDB(k), q.timingShift, k];
    end
    Xs{s} = X(1:nKeep, :, :);
    P{s}  = meta(1:nKeep, :);
    A{s}  = [repmat(s, numel(ann.start), 1), ann.isAck, ann.radio, ann.device - 1, ...
             ann.channel, ann.start, ann.len20/20e6, ann.startSample, ann.snrTargetDB, ...
             ann.cfoTrueHz, kept];
    S{s}  = [repmat([s, splitIds(s)], radios.count, 1), (1:radios.count).', ...
             [sess.deviceChannel(:); radios.channel(cfg.numDevices + 1:end)], sess.snrCentreDB, ...
             sess.drift.CfoPpm, sess.drift.IqGainDB, sess.drift.IqPhaseDeg, sess.drift.DcMag, ...
             sess.drift.IboDB];

    if s == 1
        rq4_plot_capture(cap, ann, cfg, fullfile(figDir, 'capture_session01.png'));
    end
    if s <= cfg.keepCaptures
        rq4_write_npy(fullfile(capDir, sprintf('session_%02d_iq.npy', s)), single(cap), 'complex64');
        rq4_write_csv(fullfile(capDir, sprintf('session_%02d_annotations.csv', s)), ...
            {'session', 'is_ack', 'radio', 'device', 'channel', 'start_time_s', 'duration_s', ...
             'start_sample', 'snr_target_db', 'cfo_true_hz', 'kept'}, A{s});
    end
    fprintf('Session %2d/%d (%s): %4.0f ms recorded, %d device packets, %d kept, %.0f s\n', ...
        s, cfg.numSessions, splitNames{s}, tx.duration*1e3, numel(todo), nKeep, toc(tSess));
    clear cap
end

% 3) assemble and save
X    = cat(1, Xs{:});
meta = vertcat(P{:});
out  = rq4_save_dataset(cfg, radios, X, meta, vertcat(A{:}), vertcat(S{:}));
rq4_print_summary(meta, vertcat(A{:}));
fprintf('Done in %.1f min. Outputs are in %s\n', toc(tStart)/60, cfg.outDir);
end


function out = rq4_save_dataset(cfg, radios, X, meta, ann, sessions)
% Same layout as the Sionna dataset: X.npy, y.npy, ..., partition.json, stats.json, meta.json
d = cfg.outDir;
N = size(X, 1);
if N == 0
    error('No packets were kept. Look at the figure and the session lines above.');
end
split_id = meta(:, 2);
rq4_write_npy(fullfile(d, 'X.npy'),           X, 'float32');
rq4_write_npy(fullfile(d, 'y.npy'),           int64(meta(:, 3)), 'int64');
rq4_write_npy(fullfile(d, 'session.npy'),     int64(meta(:, 1)), 'int64');
rq4_write_npy(fullfile(d, 'split_id.npy'),    uint8(split_id), 'uint8');
rq4_write_npy(fullfile(d, 'channel.npy'),     int64(meta(:, 4)), 'int64');
rq4_write_npy(fullfile(d, 'snr_db.npy'),      meta(:, 8), 'float64');
rq4_write_npy(fullfile(d, 'cfo_true_hz.npy'), meta(:, 9), 'float64');
rq4_write_npy(fullfile(d, 'cfo_est_hz.npy'),  meta(:, 10), 'float64');

tr = split_id == 0;
I = X(tr, :, 1);  Q = X(tr, :, 2);
stats.mean = [mean(double(I(:))), mean(double(Q(:)))];
stats.std  = [std(double(I(:))), std(double(Q(:)))];
rq4_write_text(fullfile(d, 'stats.json'), sprintf('{"mean": [%.8g, %.8g], "std": [%.8g, %.8g]}', ...
    stats.mean, stats.std));
ids = {};
for c = 0:2
    v = find(split_id == c) - 1;
    if isempty(v), ids{c + 1} = ''; else, ids{c + 1} = sprintf('%d, ', v); ids{c + 1} = ids{c + 1}(1:end - 2); end
end
rq4_write_text(fullfile(d, 'partition.json'), ...
    sprintf('{"train": [%s], "val": [%s], "test": [%s]}', ids{1}, ids{2}, ids{3}));

rq4_write_csv(fullfile(d, 'packets.csv'), {'session', 'split_id', 'device', 'channel', ...
    'start_time_s', 'start_sample', 'snr_target_db', 'snr_est_db', 'cfo_true_hz', 'cfo_est_hz', ...
    'iq_gain_db', 'iq_phase_deg', 'dc_mag', 'pa_backoff_db', 'timing_shift', 'annotation_row'}, meta);
rq4_write_csv(fullfile(d, 'annotations.csv'), {'session', 'is_ack', 'radio', 'device', 'channel', ...
    'start_time_s', 'duration_s', 'start_sample', 'snr_target_db', 'cfo_true_hz', 'kept'}, ann);
rq4_write_csv(fullfile(d, 'sessions.csv'), {'session', 'split_id', 'radio', 'channel', ...
    'snr_centre_db', 'drift_cfo_ppm', 'drift_iq_gain_db', 'drift_iq_phase_deg', 'drift_dc_mag', ...
    'drift_pa_backoff_db'}, sessions);
rq4_write_csv(fullfile(d, 'radios.csv'), {'radio', 'is_ap', 'ap_channel', 'cfo_ppm', ...
    'iq_gain_db', 'iq_phase_deg', 'dc_mag', 'dc_phase_rad', 'rapp_p', 'pa_backoff_db', ...
    'phase_noise_linewidth_hz'}, [(1:radios.count).', radios.isAP, radios.channel, radios.CfoPpm, ...
    radios.IqGainDB, radios.IqPhaseDeg, radios.DcMag, radios.DcPhase, radios.RappP, radios.IboDB, ...
    radios.PnLinewidthHz]);
m.description = ['RQ4 RF fingerprinting dataset, GNU Octave simulation: 802.11a/g packets on ' ...
                 'channels 1/6/11, wideband recording, band filtering, partial equalization'];
m.created = datestr(now, 'yyyy-mm-dd HH:MM');
m.num_packets = N;
m.x_layout = 'packets x cropLength x 2 (I, Q); y = device 0..numDevices-1; split_id 0 train, 1 val, 2 test';
m.config = cfg;
rq4_write_text(fullfile(d, 'meta.json'), rq4_json(m));
out.numPackets = N;
out.folder = d;
end


function rq4_print_summary(meta, ann)
nDev = sum(ann(:, 2) == 0);
fprintf('\nDevice packets recorded: %d, kept: %d (%.1f %%)\n', nDev, size(meta, 1), ...
    100*size(meta, 1)/nDev);
fprintf('Device  Packets  Mean SNR est (dB)  Median CFO error (Hz)\n');
for dv = unique(meta(:, 3)).'
    r = meta(meta(:, 3) == dv, :);
    fprintf('%6d  %7d  %17.1f  %21.0f\n', dv, size(r, 1), mean(r(:, 8)), ...
        median(abs(r(:, 10) - r(:, 9))));
end
end
