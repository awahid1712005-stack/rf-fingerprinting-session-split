function [y, a] = rq4_apply_fingerprint(x, fs, fc, radios, k, sess, jit)
%RQ4_APPLY_FINGERPRINT  Add radio k's hardware imperfections to one packet.
%   Order (same as the Sionna dataset):
%   IQ imbalance -> DC offset -> Rapp PA -> CFO + phase noise + random phase.
%   The output has the same power as the input.
a.CfoPpm     = radios.CfoPpm(k)     + sess.drift.CfoPpm(k)     + jit.cfoPpm*randn;
a.IqGainDB   = radios.IqGainDB(k)   + sess.drift.IqGainDB(k)   + jit.iqGainDB*randn;
a.IqPhaseDeg = radios.IqPhaseDeg(k) + sess.drift.IqPhaseDeg(k) + jit.iqPhaseDeg*randn;
a.DcMag      = max(0, radios.DcMag(k) + sess.drift.DcMag(k) + jit.dc*randn);
a.IboDB      = radios.IboDB(k) + sess.drift.IboDB(k) + jit.iboDB*randn;
a.CfoHz      = a.CfoPpm*1e-6*fc;
dcPh = radios.DcPhase(k) + jit.dcPhase*randn;

p0 = mean(abs(x).^2);
u  = x/sqrt(p0);

% 1) IQ imbalance: the Q branch has gain g and a phase error phi relative to I
g   = 10^(a.IqGainDB/20);
phi = a.IqPhaseDeg*pi/180;
u   = real(u) + 1i*g*(imag(u)*cos(phi) - real(u)*sin(phi));

% 2) DC offset (carrier leakage), relative to the signal RMS
u = u + a.DcMag*exp(1i*dcPh);

% 3) Power amplifier: Rapp model (saturation 1) at the input back-off
p = radios.RappP(k);
v = 10^(-a.IboDB/20)*u;
u = v./(1 + abs(v).^(2*p)).^(1/(2*p));

% 4) Oscillator: CFO, Wiener phase noise, random starting phase
n  = (0:numel(u) - 1).';
pn = cumsum(sqrt(2*pi*radios.PnLinewidthHz(k)/fs)*randn(numel(u), 1));
u  = u.*exp(1i*(2*pi*a.CfoHz*n/fs + pn + 2*pi*rand));

y = u*sqrt(p0/mean(abs(u).^2));
end
