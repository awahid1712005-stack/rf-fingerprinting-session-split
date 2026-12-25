function sess = rq4_draw_session(cfg, radios, s, splitName)
%RQ4_DRAW_SESSION  Random conditions of one session (one recording):
%   which channel each device uses, each radio's SNR at the sniffer, a
%   small drift of every fingerprint, and the multipath of every link.
rand('state', cfg.seed + 1000*s);  randn('state', cfg.seed + 1000*s);
nD = cfg.numDevices;
n  = radios.count;
sess.index = s;
sess.split = splitName;
% spread the devices evenly over the channels, in random order
ch = repmat(cfg.channels(:), ceil(nD/numel(cfg.channels)), 1);
ch = ch(randperm(numel(ch)));
sess.deviceChannel = ch(1:nD).';
sess.snrCentreDB = cfg.snrRangeDB(1) + diff(cfg.snrRangeDB)*rand(n, 1);
d = cfg.radio.drift;
sess.drift.CfoPpm     = d.cfoPpm*randn(n, 1);
sess.drift.IqGainDB   = d.iqGainDB*randn(n, 1);
sess.drift.IqPhaseDeg = d.iqPhaseDeg*randn(n, 1);
sess.drift.DcMag      = d.dc*randn(n, 1);
sess.drift.IboDB      = d.iboDB*randn(n, 1);
sess.taps = cell(n, 1);                      % multipath from each radio to the sniffer
for k = 1:n
    sess.taps{k} = rq4_multipath(cfg.delaySpreadNs, 20e6);
end
sess.newChannelPerPacket = cfg.newChannelEveryTrainPacket && strcmp(splitName, 'train');
end
