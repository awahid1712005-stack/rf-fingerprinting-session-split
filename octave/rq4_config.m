function cfg = rq4_config()
%RQ4_CONFIG  Settings for the RQ4 dataset (GNU Octave version).
%   cfg = rq4_config() returns the defaults. Change any field, then call
%   rq4_make_dataset(cfg). run_rq4_octave.m has a quick-test setup.

% ---------- General ----------
cfg.seed   = 2026;                   % radios are drawn from this seed
cfg.outDir = 'rq4_octave_dataset';   % all outputs go here

% ---------- Devices and sessions ----------
cfg.numDevices        = 10;          % known radios (devices) to fingerprint
cfg.numSessions       = 20;          % one session = one recording
cfg.split             = [14 4 2];    % train / val / test sessions (split by session)
cfg.packetsPerSession = 100;         % data packets per device per session

% ---------- WiFi network ----------
cfg.channels     = [1 6 11];         % 2.4 GHz channels; devices are spread evenly over them
cfg.dataSymbols  = 12;               % 100-byte packet at 24 Mbps (16-QAM): 12 OFDM data symbols
cfg.ackSymbols   = 2;                % ACK from the access point: 2 OFDM data symbols
cfg.sifs = 10e-6;  cfg.slot = 9e-6;  cfg.difs = 28e-6;  cfg.cwMin = 15;   % 802.11g timing

% ---------- Recording (the sniffer) ----------
cfg.captureChannel = 6;              % the recording is centred on this channel
cfg.captureRate    = 80e6;           % sample rate of the recording, a multiple of 20e6
cfg.snrRangeDB     = [5 30];         % SNR centre per radio per session
cfg.snrJitterDB    = 2;              % per-packet spread around that centre (+/-)
cfg.keepCaptures   = 1;              % save the raw recording of the first N sessions

% ---------- Multipath channel ----------
cfg.delaySpreadNs = [20 100];        % RMS delay spread, drawn per link
cfg.newChannelEveryTrainPacket = true;   % "fix 1": new channel for every training packet

% ---------- Radio fingerprint model (identical-model spread, as in the Sionna v4 data) ----------
r.cfoPpmMax           = 10;              % CFO: uniform +/-10 ppm
r.iqGainStdDB         = 0.3;             % IQ gain imbalance: normal, std 0.3 dB
r.iqPhaseStdDeg       = 1.5;             % IQ phase imbalance: normal, std 1.5 deg
r.dcRange             = [0.005 0.04];    % DC offset: 0.5-4 % of RMS, random phase
r.rappPMean           = 2.5;             % Rapp PA smoothness p
r.rappPStd            = 0.25;
r.iboMeanDB           = 7;               % PA input back-off
r.iboStdDB            = 0.5;
r.pnLinewidthMedianHz = 10;              % phase-noise linewidth: lognormal, median 10 Hz
r.pnLinewidthSigma    = 0.5;
% session drift (std) and per-packet jitter (std)
r.drift  = struct('cfoPpm', 0.5, 'iqGainDB', 0.03, 'iqPhaseDeg', 0.2, 'dc', 0.002, 'iboDB', 0.2);
r.jitter = struct('cfoPpm', 0.2, 'iqGainDB', 0.02, 'iqPhaseDeg', 0.2, 'dc', 0.002, ...
                  'dcPhase', 0.05, 'iboDB', 0.1);
cfg.radio = r;

% ---------- Pre-processing (paper Figure 2) ----------
cfg.guardSamples = 100;    % 5 us kept either side of each packet (at 20 MS/s)
cfg.reapplyCFO   = true;   % partial equalization puts the CFO back (paper); false removes it
cfg.cropLength   = 1120;   % fixed-length copy for the CNN
cfg.sliceLength  = 198;    % slicing: the paper baseline's input length
cfg.sliceStride  = 16;
cfg.plotSpanUs   = 400;    % time span of the spectrogram figure
end
