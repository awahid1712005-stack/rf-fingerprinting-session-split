function [y, q] = rq4_partial_equalize(seg, s0, pktLen, cfg)
%RQ4_PARTIAL_EQUALIZE  Paper Figure 2, step 2: partial equalization.
%   Removes the wireless channel but keeps the radio's fingerprint:
%     1. coarse CFO from the L-STF
%     2. fine timing from the L-LTF
%     3. fine CFO from the L-LTF; remove the total CFO
%     4. channel estimate from the two L-LTF symbols
%     5. equalize the whole packet with a 64-tap MMSE filter
%     6. put the CFO back, because it belongs to the fingerprint
%        (cfg.reapplyCFO = true, as in the paper; false removes it)
%     7. scale the packet to unit power (AGC)
%
%   seg     20 MS/s segment from rq4_band_filter
%   s0      expected index of the first L-STF sample in seg
%   pktLen  packet length in samples
%   y       the equalized packet (pktLen samples, starting at the L-STF)
%   q       quality info: ok, CfoEstHz, SnrEstDB, TimingShift

fs  = 20e6;
cbw = 'CBW20';
q = struct("ok", false, "CfoEstHz", NaN, "SnrEstDB", NaN, "TimingShift", NaN);
y = [];
seg = seg(:);
w = 40;                                     % timing search: +/- 40 samples (2 us)
if s0 - w < 1 || s0 + w + 399 > numel(seg)
    return
end

% 1) Coarse CFO from the L-STF (first 160 samples)
cfo1 = wlanCoarseCFOEstimate(seg(s0:s0 + 159), cbw);
segC = seg.*exp(-1j*2*pi*cfo1*(0:numel(seg) - 1).'/fs);

% 2) Fine timing: the L-LTF cross-correlation gives the start of the L-STF
off = wlanSymbolTimingEstimate(segC(s0 - w:s0 + w + 399), cbw);
if isempty(off)
    return
end
st = s0 - w + off;                          % refined first sample of the packet
if abs(st - s0) > w || st < 1 || st + pktLen - 1 > numel(seg)
    return
end

% 3) Fine CFO from the L-LTF, then remove the total CFO
cfo2 = wlanFineCFOEstimate(segC(st + 160:st + 319), cbw);
cfo  = cfo1 + cfo2;
t    = (0:pktLen - 1).'/fs;
pkt  = seg(st:st + pktLen - 1).*exp(-1j*2*pi*cfo*t);

% 4) Channel estimate: received L-LTF spectrum / ideal L-LTF spectrum.
%    Both FFT windows start b samples inside the guard interval, so the
%    window position cancels in the ratio.
ref  = wlanLLTF(wlanNonHTConfig);           % ideal L-LTF: 32-sample guard + two 64-sample symbols
b    = 8;
win1 = (33 - b):(96 - b);
win2 = (97 - b):(160 - b);
R    = fftshift(fft(ref(win1)));
Y1   = fftshift(fft(pkt(160 + win1)));
Y2   = fftshift(fft(pkt(160 + win2)));
used = [7:32, 34:59];                       % FFT bins of subcarriers -26..-1 and 1..26
H = zeros(64, 1);
H(used) = (Y1(used) + Y2(used))./(2*R(used));
noiseVar  = mean(abs(Y1(used) - Y2(used)).^2)/2;   % per-bin noise (the two symbols are identical)
sigVar    = mean(abs(R(used)).^2);                 % per-bin signal power of the reference
H(33)     = (H(32) + H(34))/2;              % DC bin: interpolate
H(1:6)    = H(7);                           % guard bins: hold the edge values
H(60:64)  = H(59);

% 5) MMSE equalizer as a 64-tap filter applied to the whole packet
W = conj(H)./(abs(H).^2 + noiseVar/sigVar);
g = circshift(ifft(ifftshift(W)), 32);      % centred on tap 33
z = conv(pkt, g);
eq = z(33:32 + pktLen);                     % remove the 32-sample filter delay

% 6) Partial equalization: the CFO is part of the fingerprint, so put it back
if cfg.reapplyCFO
    eq = eq.*exp(1j*2*pi*cfo*t);
end

% 7) AGC
y = eq/sqrt(mean(abs(eq).^2));
q.ok          = true;
q.CfoEstHz    = cfo;
q.TimingShift = st - s0;
q.SnrEstDB    = 10*log10(mean(abs(H(used)).^2)*sigVar/noiseVar);
end
