function [y, applied] = rq4_apply_fingerprint(x, fs, fc, radio, drift, jit)
%RQ4_APPLY_FINGERPRINT  Add one radio's hardware imperfections to a packet.
%   x      transmitted baseband packet (column), sample rate fs (Hz)
%   fc     carrier frequency (Hz); the CFO in Hz is ppm x fc
%   radio  one row of the radios table (rq4_draw_radios)
%   drift  this radio's drift for the current session (one row)
%   jit    per-packet jitter (cfg.radio.jitter)
%
%   Same order as the Sionna dataset:
%   IQ imbalance -> DC offset -> Rapp PA -> CFO + phase noise + random phase.
%   The output has the same power as the input, so the simulator's power
%   bookkeeping is not changed.

cfoPpm = radio.CfoPpm     + drift.CfoPpm     + jit.cfoPpm*randn;
gainDB = radio.IqGainDB   + drift.IqGainDB   + jit.iqGainDB*randn;
phDeg  = radio.IqPhaseDeg + drift.IqPhaseDeg + jit.iqPhaseDeg*randn;
dcMag  = max(0, radio.DcMag + drift.DcMag + jit.dc*randn);
dcPh   = radio.DcPhase + jit.dcPhase*randn;
iboDB  = radio.IboDB + drift.IboDB + jit.iboDB*randn;
cfoHz  = cfoPpm*1e-6*fc;
applied = struct("CfoHz", cfoHz, "IqGainDB", gainDB, "IqPhaseDeg", phDeg, ...
                 "DcMag", dcMag, "IboDB", iboDB);

p0 = mean(abs(x).^2);
if p0 == 0
    y = x;
    return
end
u = x/sqrt(p0);                                   % unit power

% 1) IQ imbalance: gain (dB) and phase (degrees) mismatch of the I and Q paths
u = iqimbal(u, gainDB, phDeg);

% 2) DC offset (carrier leakage), relative to the signal RMS
u = u + dcMag*exp(1j*dcPh);

% 3) Power amplifier: Rapp model (saturation 1) driven at the input back-off
p = radio.RappP;
v = 10^(-iboDB/20)*u;
u = v./(1 + abs(v).^(2*p)).^(1/(2*p));

% 4) Oscillator: CFO, Wiener phase noise and a random starting phase
n  = (0:numel(u) - 1).';
pn = cumsum(sqrt(2*pi*radio.PnLinewidthHz/fs)*randn(numel(u), 1));
u  = u.*exp(1j*(2*pi*cfoHz*n/fs + pn + 2*pi*rand));

y = u*sqrt(p0/mean(abs(u).^2));                   % back to the input power
end
