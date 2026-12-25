function [ann, X, txIQ] = rq4_process_capture(cfg, cap, ann)
%RQ4_PROCESS_CAPTURE  Turn one session's raw capture into dataset packets.
%   For every packet a device sent (one annotation row each):
%     band filtering (rq4_band_filter) -> partial equalization (rq4_partial_equalize)
%   Packets that overlap another packet on the same channel are dropped,
%   and so are packets the receiver cannot find.
%
%   cap   loaded IQ logger file (fields Fs, Waveform)
%   ann   annotations from rq4_run_session. Columns are added:
%         StartSample, NumCaptureSamples, InCapture, Overlap, Found,
%         CfoEstHz, SnrEstDB, TimingShift, Kept
%   X     kept packets x cfg.cropLength x 2 (I, Q), single
%   txIQ  the kept packets' full equalized IQ (cell of complex single columns)

x  = cap.Waveform;
fs = double(cap.Fs);
D  = round(fs/20e6);
fcCapture = wlanChannelFrequency(cfg.snifferChannel, 2.4);
n = height(ann);

% Where each packet sits in the capture. The annotation times should line
% up with the IQ log; rq4_capture_offset checks this and corrects any offset.
shift = rq4_capture_offset(x, fs, ann);
ann.StartSample       = round(ann.StartTime*fs) + 1 + shift;
ann.NumCaptureSamples = round(ann.NumSamples.*fs./ann.SampleRate);
G = cfg.guardSamples*D;
ann.InCapture = ann.StartSample - G >= 1 & ...
                ann.StartSample + ann.NumCaptureSamples - 1 + G <= numel(x);
ann.Overlap     = rq4_overlaps(ann, G);
ann.Found       = false(n, 1);
ann.CfoEstHz    = nan(n, 1);
ann.SnrEstDB    = nan(n, 1);
ann.TimingShift = nan(n, 1);
ann.Kept        = false(n, 1);

todo = find(ann.Role == "STA" & ann.InCapture & ~ann.Overlap);
X    = zeros(numel(todo), cfg.cropLength, 2, "single");
txIQ = cell(numel(todo), 1);
keep = false(numel(todo), 1);
for i = 1:numel(todo)
    k = todo(i);
    len20 = round(ann.NumSamples(k)*20e6/ann.SampleRate(k));      % packet length at 20 MS/s
    [seg, s0] = rq4_band_filter(x, fs, fcCapture, ann.StartSample(k), ...
        ann.NumCaptureSamples(k), ann.CenterFrequencyHz(k), cfg.guardSamples);
    [pkt, q] = rq4_partial_equalize(seg, s0, len20, cfg);
    ann.Found(k)       = q.ok;
    ann.CfoEstHz(k)    = q.CfoEstHz;
    ann.SnrEstDB(k)    = q.SnrEstDB;
    ann.TimingShift(k) = q.TimingShift;
    if q.ok && numel(pkt) >= cfg.cropLength
        X(i, :, 1) = real(pkt(1:cfg.cropLength));
        X(i, :, 2) = imag(pkt(1:cfg.cropLength));
        txIQ{i}    = single(pkt);
        keep(i)    = true;
        ann.Kept(k) = true;
    end
end
X    = X(keep, :, :);
txIQ = txIQ(keep);
end


function ov = rq4_overlaps(ann, G)
% True when another packet overlaps this one in time (with guard G) and in
% frequency (centres closer than 20 MHz). Band filtering cannot separate those.
n  = height(ann);
ov = false(n, 1);
s  = ann.StartSample;
e  = ann.StartSample + ann.NumCaptureSamples - 1;
for k = 1:n
    near = abs(ann.CenterFrequencyHz - ann.CenterFrequencyHz(k)) < 20e6;
    near(k) = false;
    ov(k) = any(near & s <= e(k) + G & e >= s(k) - G);
end
end


function shift = rq4_capture_offset(x, fs, ann)
% Offset, in capture samples, between the annotation times and the IQ log.
% Found by matching the logged power envelope (1 us bins) with the on/off
% pattern of the annotated packets. Normally 0.
bin = round(fs*1e-6);
nb  = floor(numel(x)/bin);
p   = double(sum(reshape(abs(x(1:nb*bin)).^2, bin, nb), 1)).';
m   = zeros(nb, 1);
for k = 1:height(ann)
    b0 = floor(ann.StartTime(k)*1e6) + 1;
    b1 = min(nb, ceil((ann.StartTime(k) + ann.Duration(k))*1e6));
    if b0 <= nb
        m(b0:b1) = 1;
    end
end
maxLag = min(500, nb - 1);
[r, lags] = xcorr(p - mean(p), m - mean(m), maxLag);
[~, i] = max(r);
shift = lags(i)*bin;
if shift ~= 0
    fprintf("  The IQ log is offset by %+d us from the annotation times; corrected.\n", lags(i));
end
end
