function cfg = rq4_config()
%RQ4_CONFIG  Settings for the MATLAB RQ4 dataset (Jian et al. 2020, Figure 2 style).
%   cfg = rq4_config() returns the default settings. Change any field, then
%   call rq4_make_dataset(cfg). run_rq4_dataset.m has a quick-test setup.

% ---------- General ----------
cfg.seed   = 2026;                  % the radios are drawn from this seed
cfg.outDir = "rq4_matlab_dataset";  % all outputs go here

% ---------- Devices and sessions ----------
cfg.numDevices  = 10;               % known radios (STAs) to fingerprint
cfg.numSessions = 20;               % one session = one network simulation run
cfg.split       = [14 4 2];         % train / val / test sessions (split by session)
cfg.sessionTime = 0.3;              % seconds of network time per session

% ---------- WiFi network ----------
cfg.channels       = [1 6 11];      % 2.4 GHz channels the devices are spread over
cfg.snifferChannel = 6;             % the capture is centred on this channel
cfg.mcs            = 4;             % Non-HT (802.11a/g OFDM) MCS 4 = 24 Mbps, 16-QAM
cfg.txPowerDBm     = 15;
cfg.packetBytes    = 100;           % application packet size, bytes
cfg.packetRateHz   = 500;           % packets per second per device (each device +/-10 %)
cfg.roomSize       = [20 20];       % metres; devices are placed at random inside

% ---------- Capture: sniffer node + wirelessIQLogger ----------
cfg.captureRate   = 100e6;          % IQ logger sample rate, a multiple of 20e6
cfg.snrRangeDB    = [5 30];         % SNR centre at the sniffer, per radio per session
cfg.snrJitterDB   = 2;              % per-packet spread around that centre (+/-)
cfg.noiseFigureDB = 7;              % sniffer noise figure (wlanDeviceConfig default)
cfg.keepCaptures  = 2;              % keep the raw IQ logs of the first N sessions
cfg.checkWideband = true;           % check once that the logger records other channels

% ---------- Multipath channel ----------
cfg.delaySpreadNs = [20 100];       % RMS delay spread, drawn per link
cfg.newChannelEveryTrainPacket = true;  % "fix 1": new sniffer channel for every training packet

% ---------- Radio fingerprint model (same identical-model spread as the Sionna v4 data) ----------
r.cfoPpmMax           = 10;            % CFO: uniform +/-10 ppm
r.iqGainStdDB         = 0.3;           % IQ gain imbalance: normal, std 0.3 dB
r.iqPhaseStdDeg       = 1.5;           % IQ phase imbalance: normal, std 1.5 deg
r.dcRange             = [0.005 0.04];  % DC offset: 0.5-4 % of RMS, random phase
r.rappPMean           = 2.5;           % Rapp PA smoothness p: normal, mean 2.5
r.rappPStd            = 0.25;
r.iboMeanDB           = 7;             % PA input back-off: normal, mean 7 dB
r.iboStdDB            = 0.5;
r.pnLinewidthMedianHz = 10;            % phase-noise linewidth: lognormal, median 10 Hz
r.pnLinewidthSigma    = 0.5;           % (spread of the lognormal is an assumption)
% Session drift (std) and per-packet jitter (std)
r.drift  = struct("cfoPpm", 0.5, "iqGainDB", 0.03, "iqPhaseDeg", 0.2, "dc", 0.002, "iboDB", 0.2);
r.jitter = struct("cfoPpm", 0.2, "iqGainDB", 0.02, "iqPhaseDeg", 0.2, "dc", 0.002, ...
                  "dcPhase", 0.05, "iboDB", 0.1);
cfg.radio = r;

% ---------- Pre-processing (paper Figure 2) ----------
cfg.guardSamples = 100;   % 5 us kept either side of each packet (counted at 20 MS/s)
cfg.reapplyCFO   = true;  % partial equalization puts the CFO back (paper); false = remove it
cfg.cropLength   = 1120;  % fixed-length copy for the CNN (L-STF, L-LTF, L-SIG, 9 data symbols)
cfg.sliceLength  = 198;   % slicing: the paper baseline's input length
cfg.sliceStride  = 16;
end
