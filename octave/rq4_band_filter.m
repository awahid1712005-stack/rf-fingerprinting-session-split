function [seg, s0] = rq4_band_filter(cap, fs, fcCapture, nStart, nLen, fcPacket, guard, h)
%RQ4_BAND_FILTER  Paper Figure 2, step 1: band filtering.
%   Cuts one packet's time window (plus a guard) out of the wideband
%   recording, shifts its 20 MHz channel to 0 Hz, low-pass filters it and
%   keeps every D-th sample (20 MS/s). Packets on other channels at the
%   same time are filtered out.
%   seg  the packet's 20 MS/s segment;  s0  index of its first sample in seg
D  = round(fs/20e6);
K  = (numel(h) - 1)/2;
i0 = max(1, nStart - guard*D);
i1 = min(numel(cap), nStart + nLen - 1 + guard*D);
t  = ((i0:i1).' - 1)/fs;
x  = cap(i0:i1).*exp(-1i*2*pi*(fcPacket - fcCapture)*t);
z  = conv(x, h);
z  = z(K + 1:K + numel(x));                % low-pass, delay removed
ph = mod(nStart - i0, D);                  % keep the samples in step with the packet start
seg = z(1 + ph:D:end);
s0  = (nStart - i0 - ph)/D + 1;
end
