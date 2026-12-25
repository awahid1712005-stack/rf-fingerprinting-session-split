function [y, q] = rq4_partial_equalize(seg, s0, pktLen, cfg, o)
%RQ4_PARTIAL_EQUALIZE  Paper Figure 2, step 2: partial equalization.
%   Removes the channel but keeps the radio's fingerprint:
%     1. coarse CFO from the L-STF (repeats every 16 samples)
%     2. timing: correlate with the known L-LTF symbol
%     3. fine CFO from the L-LTF (repeats every 64 samples); remove the CFO
%     4. channel estimate from the two L-LTF symbols
%     5. equalize the whole packet with a 64-tap MMSE filter
%     6. put the CFO back (cfg.reapplyCFO, as in the paper)
%     7. scale to unit power
%   q: ok, cfoEstHz, snrEstDB, timingShift
fs = 20e6;
q = struct('ok', false, 'cfoEstHz', NaN, 'snrEstDB', NaN, 'timingShift', NaN);
y = [];
seg = seg(:);
w = 40;                                         % timing search: +/- 40 samples (2 us)
if s0 - w < 1 || s0 + w + 320 + 63 > numel(seg)
    return
end
n = (0:numel(seg) - 1).';

% 1) coarse CFO, L-STF lag-16 correlation (skip the first 32 samples)
a = s0 + 32;
c = sum(seg(a + 16:s0 + 159).*conj(seg(a:s0 + 143)));
cfo1 = angle(c)*fs/(2*pi*16);
segC = seg.*exp(-1i*2*pi*cfo1*n/fs);

% 2) timing: both L-LTF symbols should line up with the known symbol
cc = filter(conj(flipud(o.ltf64)), 1, segC);    % cc(m): correlation of segC(m-63:m)
cand = (s0 - w:s0 + w).';
metric = abs(cc(cand + 192 + 63)) + abs(cc(cand + 256 + 63));
[~, i] = max(metric);
st = cand(i);
if st + pktLen - 1 > numel(seg)
    return
end

% 3) fine CFO, L-LTF lag-64 correlation; remove the total CFO
c = sum(segC(st + 256:st + 319).*conj(segC(st + 192:st + 255)));
cfo = cfo1 + angle(c)*fs/(2*pi*64);
t = (0:pktLen - 1).'/fs;
pkt = seg(st:st + pktLen - 1).*exp(-1i*2*pi*cfo*t);

% 4) channel estimate: received / ideal L-LTF spectrum, same FFT windows
b = 8;
win1 = (33 - b):(96 - b);
win2 = (97 - b):(160 - b);
R  = fftshift(fft(o.lltf(win1)));
Y1 = fftshift(fft(pkt(160 + win1)));
Y2 = fftshift(fft(pkt(160 + win2)));
u  = o.used + 33;
H  = zeros(64, 1);
H(u) = (Y1(u) + Y2(u))./(2*R(u));
noiseVar = max(mean(abs(Y1(u) - Y2(u)).^2)/2, 1e-12);
sigVar   = mean(abs(R(u)).^2);
H(33)    = (H(32) + H(34))/2;                   % DC bin: interpolate
H(1:6)   = H(7);                                % guard bins: hold the edge values
H(60:64) = H(59);

% 5) MMSE equalizer as a 64-tap filter over the whole packet
W = conj(H)./(abs(H).^2 + noiseVar/sigVar);
g = circshift(ifft(ifftshift(W)), 32);          % centred on tap 33
z = conv(pkt, g);
eq = z(33:32 + pktLen);

% 6) partial equalization keeps the CFO, which belongs to the fingerprint
if cfg.reapplyCFO
    eq = eq.*exp(1i*2*pi*cfo*t);
end

% 7) AGC
y = eq/sqrt(mean(abs(eq).^2));
q.ok = true;
q.cfoEstHz = cfo;
q.timingShift = st - s0;
q.snrEstDB = 10*log10(mean(abs(H(u)).^2)*sigVar/noiseVar);
end
