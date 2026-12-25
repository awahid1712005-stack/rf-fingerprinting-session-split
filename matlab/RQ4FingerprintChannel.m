classdef RQ4FingerprintChannel < handle
    %RQ4FINGERPRINTCHANNEL  Custom channel for wirelessNetworkSimulator.
    %   MATLAB's wlanNode has no RF impairment settings, so every simulated
    %   WiFi device would be a perfect radio. This channel gives each device
    %   its own hardware fingerprint. For every packet and every receiver it:
    %     1. applies the transmitting radio's fingerprint (once per packet,
    %        so every receiver sees the same impaired waveform)
    %     2. passes the packet through a multipath channel for that link
    %     3. applies the large-scale loss. For the sniffer, the loss is set
    %        so the packet arrives at the session's target SNR.
    %   Every packet that reaches the sniffer is also logged as a ground-truth
    %   annotation: which radio sent it, when, on which channel and with which
    %   impairment values. These are the "boxes" in the paper's Figure 2.
    %
    %   Plug it in with:
    %     chan = RQ4FingerprintChannel(cfg, radios, sess, aps, apChannels, stas, sniffer);
    %     addChannelModel(networkSimulator, @(rxInfo, txData) chan.apply(rxInfo, txData));

    properties (SetAccess = private)
        Cfg
        Radios          % radios table (rq4_draw_radios)
        Sess            % session settings (rq4_make_dataset > rq4_draw_session)
        RadioOfNode     % node ID -> row of the radios table
        RoleOfNode      % node ID -> 'STA' or 'AP'
        SnifferID
        NoiseFloorDBm   % sniffer noise power in 20 MHz
    end

    properties (Access = private)
        Cache           % transmitter ID -> last fingerprinted packet
        Taps            % 'txID_rxID' -> multipath taps of that link
        Ann = {}        % annotations, one struct per packet seen by the sniffer
        NextPacketId = 0
    end

    methods
        function obj = RQ4FingerprintChannel(cfg, radios, sess, aps, apChannels, stas, sniffer)
            obj.Cfg    = cfg;
            obj.Radios = radios;
            obj.Sess   = sess;
            obj.RadioOfNode = containers.Map('KeyType', 'double', 'ValueType', 'double');
            obj.RoleOfNode  = containers.Map('KeyType', 'double', 'ValueType', 'char');
            for d = 1:numel(stas)                       % STA d uses radio row d
                obj.RadioOfNode(double(stas{d}.ID)) = d;
                obj.RoleOfNode(double(stas{d}.ID))  = 'STA';
            end
            for i = 1:numel(aps)                        % the AP on channel c uses its AP row
                row = find(radios.Role == "AP" & radios.Channel == apChannels(i), 1);
                obj.RadioOfNode(double(aps{i}.ID)) = row;
                obj.RoleOfNode(double(aps{i}.ID))  = 'AP';
            end
            obj.SnifferID     = double(sniffer.ID);
            obj.NoiseFloorDBm = -174 + 10*log10(20e6) + cfg.noiseFigureDB;
            obj.Cache = containers.Map('KeyType', 'double', 'ValueType', 'any');
            obj.Taps  = containers.Map('KeyType', 'char', 'ValueType', 'any');
        end

        function rxData = apply(obj, rxInfo, txData)
            %APPLY  Called by the simulator for every packet and every receiver.
            rxData = txData;
            if txData.Abstraction
                error("RQ4:abstractPHY", ...
                    "RQ4FingerprintChannel needs PHYModel=""full-phy"" (real IQ samples).");
            end
            if isempty(txData.Data)
                return
            end

            % 1) Transmitter fingerprint
            [y, fp] = obj.fingerprinted(txData);

            % 2) Multipath for this link (same length, so Duration is unchanged)
            rxID = double(rxInfo.ID);
            isSniffer = (rxID == obj.SnifferID);
            h = obj.linkTaps(double(txData.TransmitterID), rxID, txData.SampleRate, ...
                isSniffer && obj.Sess.newChannelPerPacket);
            y = filter(h, 1, y);

            % 3) Large-scale loss
            if isSniffer
                snrDB = obj.Cfg.snrJitterDB*(2*rand - 1);
                if fp.Radio > 0
                    snrDB = snrDB + obj.Sess.snrCentreDB(fp.Radio);
                else
                    snrDB = snrDB + mean(obj.Cfg.snrRangeDB);
                end
                lossDB = txData.Power - (obj.NoiseFloorDBm + snrDB);
                obj.logPacket(txData, fp, snrDB, size(y, 1));
            else
                d = max(1, norm(txData.TransmitterPosition - rxInfo.Position));
                lossDB = fspl(d, 299792458/txData.CenterFrequency);
            end
            nRx = max(1, rxInfo.NumReceiveAntennas);
            rxData.Data  = cast(repmat(y, 1, nRx)*10^(-lossDB/20), 'like', txData.Data);
            rxData.Power = txData.Power - lossDB;
        end

        function T = annotationTable(obj)
            %ANNOTATIONTABLE  One row per packet the sniffer received.
            if isempty(obj.Ann)
                T = table();
            else
                T = struct2table(vertcat(obj.Ann{:}));
            end
        end
    end

    methods (Access = private)
        function [y, fp] = fingerprinted(obj, txData)
            % The fingerprint is drawn once per packet and reused for every receiver.
            id = double(txData.TransmitterID);
            n  = size(txData.Data, 1);
            if isKey(obj.Cache, id)
                c = obj.Cache(id);
                if c.StartTime == txData.StartTime && c.N == n
                    y = c.y;
                    fp = c.fp;
                    return
                end
            end
            x = double(txData.Data(:, 1));
            radio = 0;
            if isKey(obj.RadioOfNode, id)
                radio = obj.RadioOfNode(id);
            end
            obj.NextPacketId = obj.NextPacketId + 1;
            fp = struct("PacketId", obj.NextPacketId, "Radio", radio, "CfoHz", 0, ...
                "IqGainDB", 0, "IqPhaseDeg", 0, "DcMag", 0, "IboDB", NaN);
            if radio > 0
                [y, a] = rq4_apply_fingerprint(x, txData.SampleRate, txData.CenterFrequency, ...
                    obj.Radios(radio, :), obj.Sess.drift(radio, :), obj.Cfg.radio.jitter);
                fp.CfoHz = a.CfoHz;
                fp.IqGainDB = a.IqGainDB;
                fp.IqPhaseDeg = a.IqPhaseDeg;
                fp.DcMag = a.DcMag;
                fp.IboDB = a.IboDB;
            else
                y = x;
            end
            obj.Cache(id) = struct("StartTime", txData.StartTime, "N", n, "y", y, "fp", fp);
        end

        function h = linkTaps(obj, txID, rxID, fs, drawNew)
            % Tapped delay line with an exponential power delay profile and
            % Rayleigh taps, unit energy. Static for the session unless drawNew.
            key = sprintf('%d_%d', txID, rxID);
            if ~drawNew && isKey(obj.Taps, key)
                h = obj.Taps(key);
                return
            end
            tau = (obj.Cfg.delaySpreadNs(1) + diff(obj.Cfg.delaySpreadNs)*rand)*1e-9;
            k = (0:max(1, ceil(5*tau*fs))).';
            p = exp(-k/(tau*fs));
            p = p/sum(p);
            h = sqrt(p/2).*(randn(size(k)) + 1j*randn(size(k)));
            h = h/norm(h);
            obj.Taps(key) = h;
        end

        function logPacket(obj, txData, fp, snrDB, nSamp)
            id = double(txData.TransmitterID);
            role = "other";
            if isKey(obj.RoleOfNode, id)
                role = string(obj.RoleOfNode(id));
            end
            fc = txData.CenterFrequency;
            a = struct( ...
                "Session", obj.Sess.index, ...
                "PacketId", fp.PacketId, ...
                "TxNodeID", id, ...
                "Radio", fp.Radio, ...
                "Role", role, ...
                "Channel", round((fc - 2.407e9)/5e6), ...
                "CenterFrequencyHz", fc, ...
                "BandwidthHz", txData.Bandwidth, ...
                "StartTime", txData.StartTime, ...
                "Duration", txData.Duration, ...
                "NumSamples", nSamp, ...
                "SampleRate", txData.SampleRate, ...
                "SnrTargetDB", snrDB, ...
                "CfoTrueHz", fp.CfoHz, ...
                "IqGainDB", fp.IqGainDB, ...
                "IqPhaseDeg", fp.IqPhaseDeg, ...
                "DcMag", fp.DcMag, ...
                "IboDB", fp.IboDB);
            obj.Ann{end + 1, 1} = a;
        end
    end
end
