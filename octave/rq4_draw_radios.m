function radios = rq4_draw_radios(cfg)
%RQ4_DRAW_RADIOS  Fixed hardware fingerprint of every radio.
%   Radios 1..cfg.numDevices are the devices to fingerprint. Radio
%   numDevices+i is the access point on channel cfg.channels(i).
%   All radios are one nominal model with a small unit-to-unit spread
%   (assumed values until the SDR datasheet is available).
r = cfg.radio;
nD = cfg.numDevices;
nA = numel(cfg.channels);
n  = nD + nA;
radios.isAP    = [false(nD, 1); true(nA, 1)];
radios.channel = [nan(nD, 1); cfg.channels(:)];
radios.CfoPpm        = r.cfoPpmMax*(2*rand(n, 1) - 1);
radios.IqGainDB      = r.iqGainStdDB*randn(n, 1);
radios.IqPhaseDeg    = r.iqPhaseStdDeg*randn(n, 1);
radios.DcMag         = r.dcRange(1) + diff(r.dcRange)*rand(n, 1);
radios.DcPhase       = 2*pi*rand(n, 1);
radios.RappP         = max(1, r.rappPMean + r.rappPStd*randn(n, 1));
radios.IboDB         = r.iboMeanDB + r.iboStdDB*randn(n, 1);
radios.PnLinewidthHz = r.pnLinewidthMedianHz*exp(r.pnLinewidthSigma*randn(n, 1));
radios.count = n;
end
