function radios = rq4_draw_radios(cfg)
%RQ4_DRAW_RADIOS  Draw the fixed hardware fingerprint of every radio.
%   Rows 1..cfg.numDevices are the devices (STAs) to fingerprint. One more
%   row per channel in cfg.channels is the access point (AP) on that
%   channel. All radios are one nominal model with a small unit-to-unit
%   spread; the values are assumed until the SDR datasheet is available.
%   Call rng(cfg.seed) first so the radios are the same in every run.

r    = cfg.radio;
nDev = cfg.numDevices;
nAP  = numel(cfg.channels);
n    = nDev + nAP;

radios = table();
radios.Index   = (1:n)';
radios.Role    = [repmat("STA", nDev, 1); repmat("AP", nAP, 1)];
radios.Name    = ["STA" + (1:nDev)'; "AP_ch" + cfg.channels(:)];
radios.Channel = [nan(nDev, 1); cfg.channels(:)];   % APs stay on their channel

radios.CfoPpm        = r.cfoPpmMax*(2*rand(n, 1) - 1);
radios.IqGainDB      = r.iqGainStdDB*randn(n, 1);
radios.IqPhaseDeg    = r.iqPhaseStdDeg*randn(n, 1);
radios.DcMag         = r.dcRange(1) + diff(r.dcRange)*rand(n, 1);
radios.DcPhase       = 2*pi*rand(n, 1);
radios.RappP         = max(1, r.rappPMean + r.rappPStd*randn(n, 1));
radios.IboDB         = r.iboMeanDB + r.iboStdDB*randn(n, 1);
radios.PnLinewidthHz = r.pnLinewidthMedianHz*exp(r.pnLinewidthSigma*randn(n, 1));
end
