function [cap, ann] = rq4_build_capture(cfg, radios, sess, tx, o, h)
%RQ4_BUILD_CAPTURE  The raw recording: what a sniffer centred on
%   cfg.captureChannel receives over cfg.captureRate (80 MHz by default).
%   Every packet gets its radio's fingerprint and its multipath, is scaled
%   to its SNR, moved to its channel's frequency and added at its start
%   time. Receiver noise is added last. This is the "WiFi signals" panel of
%   the paper's Figure 2. ann lists every transmission (the ground truth).
fs  = cfg.captureRate;
D   = round(fs/20e6);
K   = (numel(h) - 1)/2;
fc0 = 2407e6 + 5e6*cfg.captureChannel;
N   = ceil(tx.duration*fs);
cap = complex(zeros(N, 1));
nTx = numel(tx.start);
ann = tx;
ann.startSample = round(tx.start*fs) + 1;
ann.snrTargetDB = zeros(nTx, 1);
ann.cfoTrueHz = zeros(nTx, 1);  ann.iqGainDB = zeros(nTx, 1);  ann.iqPhaseDeg = zeros(nTx, 1);
ann.dcMag = zeros(nTx, 1);      ann.iboDB = zeros(nTx, 1);
for k = 1:nTx
    r  = tx.radio(k);
    fc = 2407e6 + 5e6*tx.channel(k);
    if tx.isAck(k)
        x = rq4_wifi_packet(o, cfg.ackSymbols);
    else
        x = rq4_wifi_packet(o, cfg.dataSymbols);
    end
    [y, a] = rq4_apply_fingerprint(x, 20e6, fc, radios, r, sess, cfg.radio.jitter);
    if ~tx.isAck(k) && sess.newChannelPerPacket
        hm = rq4_multipath(cfg.delaySpreadNs, 20e6);     % fix 1: new channel per training packet
    else
        hm = sess.taps{r};
    end
    y = filter(hm, 1, y);
    snr = sess.snrCentreDB(r) + cfg.snrJitterDB*(2*rand - 1);
    y = y*sqrt(10^(snr/10)/mean(abs(y).^2));            % in-band noise power is 1
    % up to the recording rate, then to the channel's offset from the centre
    L  = numel(y);
    xu = zeros(D*L, 1);
    xu(1:D:end) = y;
    z = conv(xu, D*h);
    z = z(K + 1:K + D*L);
    n0 = ann.startSample(k);
    t  = (n0 - 1 + (0:D*L - 1).')/fs;
    z  = z.*exp(1i*2*pi*(fc - fc0)*t);
    n1 = min(N, n0 + D*L - 1);
    cap(n0:n1) = cap(n0:n1) + z(1:n1 - n0 + 1);
    ann.snrTargetDB(k) = snr;   ann.cfoTrueHz(k) = a.CfoHz;
    ann.iqGainDB(k) = a.IqGainDB;  ann.iqPhaseDeg(k) = a.IqPhaseDeg;
    ann.dcMag(k) = a.DcMag;        ann.iboDB(k) = a.IboDB;
end
% receiver noise: power 1 inside each 20 MHz channel
cap = cap + sqrt(D/2)*(randn(N, 1) + 1i*randn(N, 1));
end
