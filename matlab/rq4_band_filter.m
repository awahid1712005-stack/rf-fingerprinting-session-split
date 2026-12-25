function [seg, s0] = rq4_band_filter(x, fs, fcCapture, nStart, nLen, fcPacket, guard)
%RQ4_BAND_FILTER  Paper Figure 2, step 1: band filtering.
%   Pulls one packet out of the wideband capture: it cuts the packet's time
%   window (plus a guard), shifts the packet's 20 MHz channel to 0 Hz,
%   low-pass filters it to 20 MHz and resamples it to 20 MS/s. Other
%   channels, which may be busy at the same time, are filtered out.
%
%   x          capture (column) at sample rate fs, a multiple of 20 MHz
%   fcCapture  centre frequency of the capture (Hz)
%   nStart     first capture sample of the packet; nLen its length in capture samples
%   fcPacket   centre frequency of the packet's channel (Hz)
%   guard      samples kept either side of the packet, counted at 20 MS/s
%
%   seg        the packet's 20 MS/s baseband segment
%   s0         index of the packet's first sample in seg

D  = round(fs/20e6);
G  = guard*D;
i0 = max(1, nStart - G);
i1 = min(numel(x), nStart + nLen - 1 + G);
t  = ((i0:i1).' - 1)/fs;                                  % capture time of each sample
seg = double(x(i0:i1)).*exp(-1j*2*pi*(fcPacket - fcCapture)*t);
if D > 1
    seg = resample(seg, 1, D);                            % 20 MHz low-pass + decimate
end
s0 = round((nStart - i0)/D) + 1;
end
