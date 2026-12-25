function out = rq4_make_dataset(cfg)
%RQ4_MAKE_DATASET  Build the RQ4 RF fingerprinting dataset with MATLAB's WLAN
%   system-level simulator, following Figure 2 of Jian et al. (2020).
%
%   out = rq4_make_dataset(cfg)     % cfg from rq4_config
%
%   Paper Figure 2           This code
%   --------------           ---------
%   WiFi signals             A WiFi network (APs and STAs on channels 1, 6, 11)
%                            runs in wirelessNetworkSimulator. A sniffer node
%                            records the raw wideband IQ with wirelessIQLogger,
%                            and every transmission is annotated with its
%                            device, time and channel (the boxes in the figure).
%   Band filtering           rq4_band_filter
%   Partial equalization     rq4_partial_equalize
%   Slicing                  rq4_slice (normally done by the training loader)
%   Classifier               the CNN / feature models
%
%   MATLAB's WiFi nodes are ideal radios, so the device fingerprints (CFO,
%   IQ imbalance, DC offset, PA nonlinearity, phase noise) are added by
%   RQ4FingerprintChannel, a custom channel plugged into the simulator.
%
%   Needs MATLAB R2026a or newer with WLAN Toolbox, Wireless Network
%   Toolbox, Communications Toolbox and Signal Processing Toolbox.

if nargin < 1
    cfg = rq4_config();
end
rq4_check_requirements(cfg);
tStart = tic;
capDir = fullfile(cfg.outDir, "captures");
figDir = fullfile(cfg.outDir, "figures");
for f = [cfg.outDir, capDir, figDir]
    if ~isfolder(f)
        mkdir(f);
    end
end

% 1) Radios: drawn once from the seed, the same in every session
rng(cfg.seed, "twister");
radios = rq4_draw_radios(cfg);

% 2) Check once that the IQ logger records channels other than its own
if cfg.checkWideband && any(cfg.channels ~= cfg.snifferChannel)
    if ~rq4_wideband_check(cfg, radios)
        warning("RQ4:wideband", "The IQ logger did not record the other channels, " + ...
            "so every device will use channel %d. See the README.", cfg.snifferChannel);
        cfg.channels = cfg.snifferChannel;
    end
end

% 3) Sessions: simulate, record, then band filter + partially equalize each packet
splitNames = repelem(["train", "val", "test"], cfg.split);
fcCapture  = wlanChannelFrequency(cfg.snifferChannel, 2.4);
annAll   = cell(cfg.numSessions, 1);
Xs       = cell(cfg.numSessions, 1);
IQs      = cell(cfg.numSessions, 1);
sessRows = cell(cfg.numSessions, 1);
for s = 1:cfg.numSessions
    tSess = tic;
    sess = rq4_draw_session(cfg, radios, s, splitNames(s));
    [capFile, ann] = rq4_run_session(cfg, radios, sess, capDir);
    if isempty(ann)
        error("RQ4:noPackets", "The sniffer received no packets in session %d.", s);
    end
    cap = load(capFile);
    [ann, Xs{s}, IQs{s}] = rq4_process_capture(cfg, cap, ann);
    ann.Split = repmat(splitNames(s), height(ann), 1);
    annAll{s}   = ann;
    sessRows{s} = rq4_session_rows(sess, radios);
    if s == 1
        rq4_plot_capture(cap, ann, fcCapture, fullfile(figDir, "capture_session01.png"));
    end
    clear cap
    if s > cfg.keepCaptures
        delete(capFile);
    end
    fprintf("Session %2d/%d (%s): %d device packets recorded, %d kept, %.0f s\n", ...
        s, cfg.numSessions, splitNames(s), sum(ann.Role == "STA"), sum(ann.Kept), toc(tSess));
end

% 4) Assemble, save and summarise
annotations = vertcat(annAll{:});
packets     = annotations(annotations.Kept, :);    % same order as the rows of X
X    = cat(1, Xs{:});
txIQ = vertcat(IQs{:});
out  = rq4_save_dataset(cfg, radios, annotations, packets, X, txIQ, vertcat(sessRows{:}));
rq4_print_summary(annotations, packets);
fprintf("Done in %.1f min. Outputs are in %s\n", toc(tStart)/60, cfg.outDir);
end


function rq4_check_requirements(cfg)
if isMATLABReleaseOlderThan("R2026a")
    error("RQ4:release", "wirelessIQLogger needs MATLAB R2026a or newer; this is R%s.", ...
        version("-release"));
end
names = ["wlanNode", "wirelessNetworkSimulator", "wirelessIQLogger", ...
         "wlanSymbolTimingEstimate", "iqimbal", "fspl", "resample", "spectrogram"];
for nm = names
    if isempty(which(nm))
        error("RQ4:missing", "%s was not found. You need WLAN Toolbox, Wireless Network " + ...
            "Toolbox, Communications Toolbox and Signal Processing Toolbox.", nm);
    end
end
if mod(cfg.captureRate, 20e6) ~= 0
    error("RQ4:rate", "cfg.captureRate must be a multiple of 20e6.");
end
if sum(cfg.split) ~= cfg.numSessions
    error("RQ4:split", "sum(cfg.split) must equal cfg.numSessions.");
end
fc  = arrayfun(@(c) wlanChannelFrequency(c, 2.4), cfg.channels);
fc0 = wlanChannelFrequency(cfg.snifferChannel, 2.4);
if any(abs(fc - fc0) + 10e6 > cfg.captureRate/2)
    error("RQ4:band", "Some channels fall outside the capture bandwidth; raise cfg.captureRate.");
end
end


function sess = rq4_draw_session(cfg, radios, s, splitName)
% Random conditions of one session: which channel each device uses, where
% it is, its SNR at the sniffer, and a small drift of every radio's fingerprint.
rng(cfg.seed + 1000*s, "twister");           % own random stream per session
nD = cfg.numDevices;
nR = height(radios);
sess.index = s;
sess.split = splitName;
sess.time  = cfg.sessionTime;
sess.deviceChannel = cfg.channels(randi(numel(cfg.channels), 1, nD));
sess.devicePos   = [(rand(nD, 1) - 0.5)*cfg.roomSize(1), ...
                    (rand(nD, 1) - 0.5)*cfg.roomSize(2), ones(nD, 1)];
sess.rateScale   = 0.9 + 0.2*rand(1, nD);
sess.snrCentreDB = cfg.snrRangeDB(1) + diff(cfg.snrRangeDB)*rand(1, nR);
d = cfg.radio.drift;
sess.drift = table(d.cfoPpm*randn(nR, 1), d.iqGainDB*randn(nR, 1), d.iqPhaseDeg*randn(nR, 1), ...
    d.dc*randn(nR, 1), d.iboDB*randn(nR, 1), ...
    'VariableNames', {'CfoPpm', 'IqGainDB', 'IqPhaseDeg', 'DcMag', 'IboDB'});
sess.newChannelPerPacket = cfg.newChannelEveryTrainPacket && splitName == "train";
end


function ok = rq4_wideband_check(cfg, radios)
% Runs a 20 ms network with one device on another channel and checks that
% its packets show up in the sniffer's IQ log after band filtering.
other = cfg.channels(find(cfg.channels ~= cfg.snifferChannel, 1));
fprintf("Checking that the IQ logger records channel %d while centred on channel %d ... ", ...
    other, cfg.snifferChannel);
p = cfg;
p.numDevices = 1;
sess = rq4_draw_session(p, radios, 0, "test");
sess.deviceChannel = other;
sess.snrCentreDB(:) = 25;
sess.time = 0.02;
tmpDir = tempname;
mkdir(tmpDir);
cleanup = onCleanup(@() rmdir(tmpDir, "s"));
[capFile, ann] = rq4_run_session(p, radios, sess, tmpDir);
cap = load(capFile);
fs  = double(cap.Fs);
D   = round(fs/20e6);
fcCapture = wlanChannelFrequency(cfg.snifferChannel, 2.4);
sta = ann(ann.Role == "STA", :);
ratio = nan(height(sta), 1);
for k = 1:height(sta)
    nStart = round(sta.StartTime(k)*fs) + 1;
    nLen   = round(sta.NumSamples(k)*fs/sta.SampleRate(k));
    if nStart <= cfg.guardSamples*D || nStart + nLen + cfg.guardSamples*D > numel(cap.Waveform)
        continue
    end
    [seg, s0] = rq4_band_filter(cap.Waveform, fs, fcCapture, nStart, nLen, ...
        sta.CenterFrequencyHz(k), cfg.guardSamples);
    sig   = seg(s0 + 20:s0 + round(nLen/D) - 20);
    noise = seg(1:s0 - 20);
    ratio(k) = 10*log10(mean(abs(sig).^2)/mean(abs(noise).^2));
end
ok = median(ratio, "omitnan") > 10;
if ok
    fprintf("yes (%.0f dB above the noise)\n", median(ratio, "omitnan"));
else
    fprintf("no\n");
end
clear cleanup
end


function T = rq4_session_rows(sess, radios)
% One row per radio: its channel, SNR centre and fingerprint drift in this session.
n  = height(radios);
ch = radios.Channel;
ch(1:numel(sess.deviceChannel)) = sess.deviceChannel(:);
T = table(repmat(sess.index, n, 1), repmat(sess.split, n, 1), radios.Index, radios.Name, ...
    radios.Role, ch, sess.snrCentreDB(:), sess.drift.CfoPpm, sess.drift.IqGainDB, ...
    sess.drift.IqPhaseDeg, sess.drift.DcMag, sess.drift.IboDB, ...
    'VariableNames', {'Session', 'Split', 'Radio', 'Name', 'Role', 'Channel', 'SnrCentreDB', ...
    'DriftCfoPpm', 'DriftIqGainDB', 'DriftIqPhaseDeg', 'DriftDcMag', 'DriftIboDB'});
end


function out = rq4_save_dataset(cfg, radios, annotations, packets, X, txIQ, sessions)
% Writes the dataset in the same layout as the Sionna one (X, y, partition,
% stats, meta), plus the per-packet metadata and the raw annotations.
outDir = cfg.outDir;
N = height(packets);
if N == 0
    error("RQ4:empty", "No packets were kept. Check the figure and the summary of session 1.");
end
y           = int64(packets.Radio - 1);     % device ID 0..numDevices-1
session     = int64(packets.Session);
split_id    = zeros(N, 1, "uint8");         % 0 train, 1 val, 2 test
split_id(packets.Split == "val")  = 1;
split_id(packets.Split == "test") = 2;
snr_db      = packets.SnrEstDB;
cfo_true_hz = packets.CfoTrueHz;
cfo_est_hz  = packets.CfoEstHz;
channel     = int64(packets.Channel);

% Full-length packets, one after another, as I and Q columns
lens      = cellfun(@numel, txIQ);
tx_length = int64(lens);
tx_offset = int64([0; cumsum(lens(1:end - 1))]);      % 0-based start of each packet
allIQ     = vertcat(txIQ{:});
tx_iq     = single([real(allIQ), imag(allIQ)]);

% Normalisation statistics from the training packets only
Xtr = X(split_id == 0, :, :);
stats.mean = [mean(Xtr(:, :, 1), "all"), mean(Xtr(:, :, 2), "all")];
stats.std  = [std(Xtr(:, :, 1), 0, "all"), std(Xtr(:, :, 2), 0, "all")];
clear Xtr

out.dataset = fullfile(outDir, "rq4_dataset.mat");
save(out.dataset, "X", "y", "session", "split_id", "snr_db", "cfo_true_hz", "cfo_est_hz", ...
    "channel", "tx_iq", "tx_offset", "tx_length", "stats", "-v7.3");
writetable(packets,     fullfile(outDir, "packets.csv"));
writetable(annotations, fullfile(outDir, "annotations.csv"));
writetable(radios,      fullfile(outDir, "radios.csv"));
writetable(sessions,    fullfile(outDir, "sessions.csv"));

idx = @(code) strjoin(string(find(split_id == code) - 1), ", ");
rq4_write_text(fullfile(outDir, "partition.json"), sprintf( ...
    '{"train": [%s], "val": [%s], "test": [%s]}', idx(0), idx(1), idx(2)));
rq4_write_text(fullfile(outDir, "stats.json"), sprintf( ...
    '{"mean": [%.8g, %.8g], "std": [%.8g, %.8g]}', stats.mean, stats.std));
meta = struct( ...
    "description", "RQ4 RF fingerprinting dataset, MATLAB WLAN system-level simulation " + ...
                   "(wirelessIQLogger capture, band filtering, partial equalization)", ...
    "created", string(datetime("now")), ...
    "matlab_release", string(version("-release")), ...
    "num_packets", N, ...
    "x_layout", "packets x cropLength x 2 (I, Q); y = device ID 0..numDevices-1; " + ...
                "split_id 0 train, 1 val, 2 test", ...
    "config", cfg, ...
    "radios", table2struct(radios));
rq4_write_text(fullfile(outDir, "meta.json"), jsonencode(meta, PrettyPrint=true));
out.packets = fullfile(outDir, "packets.csv");
out.annotations = fullfile(outDir, "annotations.csv");
out.figure = fullfile(outDir, "figures", "capture_session01.png");
out.numPackets = N;
end


function rq4_write_text(file, txt)
fid = fopen(file, "w");
fprintf(fid, "%s", txt);
fclose(fid);
end


function rq4_print_summary(annotations, packets)
sta = annotations(annotations.Role == "STA", :);
fprintf("\nDevice packets the sniffer received: %d\n", height(sta));
fprintf("  dropped, overlapping another packet on the same channel: %d\n", ...
    sum(sta.InCapture & sta.Overlap));
fprintf("  dropped, cut off at the start or end of a capture: %d\n", sum(~sta.InCapture));
fprintf("  dropped, not found by the receiver or too short: %d\n", ...
    sum(sta.InCapture & ~sta.Overlap & ~sta.Kept));
fprintf("  kept: %d\n\n", height(packets));
fprintf("Device  Packets  Mean SNR (dB)  Median CFO error (Hz)\n");
for d = unique(packets.Radio).'
    r = packets(packets.Radio == d, :);
    fprintf("%6d  %7d  %13.1f  %21.0f\n", d - 1, height(r), mean(r.SnrEstDB), ...
        median(abs(r.CfoEstHz - r.CfoTrueHz)));
end
end
