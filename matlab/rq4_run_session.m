function [capFile, ann, info] = rq4_run_session(cfg, radios, sess, capDir)
%RQ4_RUN_SESSION  Simulate one WiFi network session and record it.
%   Builds the network for session sess (see rq4_draw_session in
%   rq4_make_dataset), runs it in wirelessNetworkSimulator and logs the raw
%   IQ at a sniffer node with wirelessIQLogger.
%     capFile  MAT file written by the IQ logger (fields Fs, Metadata, Waveform)
%     ann      one row per transmission the sniffer received (ground truth)
%     info     node statistics and node IDs
%
%   Network: one AP per channel in use, and the cfg.numDevices STAs
%   (the devices to fingerprint), each associated with the AP on its
%   channel and sending uplink packets to it. All nodes use the full MAC
%   and the full PHY, so every frame is a real 802.11a/g (Non-HT) waveform.

networkSimulator = wirelessNetworkSimulator.init;
usedCh = unique(sess.deviceChannel);
nCh    = numel(usedCh);

% Access points, one per channel in use, on a 5 m circle
ang   = 2*pi*(0:nCh - 1).'/nCh;
apPos = [5*cos(ang), 5*sin(ang), 2*ones(nCh, 1)];
aps = cell(1, nCh);
for i = 1:nCh
    apCfg = wlanDeviceConfig(Mode="AP", BandAndChannel=[2.4 usedCh(i)], ...
        ChannelBandwidth=20e6, TransmissionFormat="Non-HT", MCS=cfg.mcs, ...
        TransmitPower=cfg.txPowerDBm, DisableRTS=true);
    aps{i} = wlanNode(Name="AP_ch" + usedCh(i), Position=apPos(i, :), ...
        DeviceConfig=apCfg, MACModel="full-mac", PHYModel="full-phy");
end

% Stations: the devices whose fingerprints we want
stas = cell(1, cfg.numDevices);
for d = 1:cfg.numDevices
    staCfg = wlanDeviceConfig(Mode="STA", BandAndChannel=[2.4 sess.deviceChannel(d)], ...
        ChannelBandwidth=20e6, TransmissionFormat="Non-HT", MCS=cfg.mcs, ...
        TransmitPower=cfg.txPowerDBm, DisableRTS=true);
    stas{d} = wlanNode(Name="STA" + d, Position=sess.devicePos(d, :), ...
        DeviceConfig=staCfg, MACModel="full-mac", PHYModel="full-phy");
end

% Associate each STA with the AP on its channel and give it uplink traffic
for i = 1:nCh
    members = find(sess.deviceChannel == usedCh(i));
    associateStations(aps{i}, [stas{members}]);
    for d = members
        rateKbps = cfg.packetRateHz*sess.rateScale(d)*cfg.packetBytes*8/1e3;
        traffic = networkTrafficOnOff(DataRate=rateKbps, PacketSize=cfg.packetBytes, OnTime=Inf);
        addTrafficSource(stas{d}, traffic, DestinationNode=aps{i});
    end
end

% Sniffer: an idle STA on the capture channel. Adjacent-channel modelling
% with no frequency limit lets it hear the other channels too.
snCfg = wlanDeviceConfig(Mode="STA", BandAndChannel=[2.4 cfg.snifferChannel], ...
    ChannelBandwidth=20e6, TransmissionFormat="Non-HT", NoiseFigure=cfg.noiseFigureDB, ...
    InterferenceModeling="non-overlapping-adjacent-channel", MaxInterferenceOffset=Inf);
sniffer = wlanNode(Name="Sniffer", Position=[0 0 1], DeviceConfig=snCfg, ...
    MACModel="full-mac", PHYModel="full-phy");

nodes = [aps{:}, stas{:}, sniffer];
addNodes(networkSimulator, nodes);

% Device fingerprints + multipath + path loss, and the annotation log
chan = RQ4FingerprintChannel(cfg, radios, sess, aps, usedCh, stas, sniffer);
addChannelModel(networkSimulator, @(rxInfo, txData) chan.apply(rxInfo, txData));

% The raw recording ("WiFi signals" in the paper's Figure 2)
capFile = fullfile(capDir, sprintf("session_%02d.mat", sess.index));
if isfile(capFile)
    delete(capFile);
end
iqLogger = wirelessIQLogger(sniffer, FileName=capFile, SampleRate=cfg.captureRate); %#ok<NASGU>

run(networkSimulator, sess.time);

ann = chan.annotationTable();
info.stats      = statistics(nodes);
info.snifferID  = sniffer.ID;
info.staIDs     = cellfun(@(n) n.ID, stas);
info.apIDs      = cellfun(@(n) n.ID, aps);
info.apChannels = usedCh;
clear iqLogger
end
