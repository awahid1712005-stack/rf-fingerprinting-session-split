function oracle_simulate(mode)
% ORACLE_SIMULATE  Simulated WiFi data in the style of the ORACLE paper
% (Sankhe et al., "ORACLE", IEEE INFOCOM 2019). Plain Octave, no packages.
%
%   oracle_simulate            figures + dataset (about 1/100 of the paper's size)
%   oracle_simulate('figures') only the figures
%   oracle_simulate('data')    only the dataset
%   oracle_simulate('paper')   dataset at the paper's size (needs about 11 GB of disk)
%
% Everything goes into a new folder "oracle_dataset" in the current folder.
% All of it is simulated. None of it is the paper's own recorded data.

  if nargin < 1, mode = 'all'; end
  if ~any(strcmp(mode, {'all', 'figures', 'data', 'paper'}))
    error('Use ''all'', ''figures'', ''data'' or ''paper''.');
  end
  cfg = settings(mode);
  set_seed(cfg.seed);
  if ~exist(cfg.out, 'dir'), mkdir(cfg.out); end
  t0 = tic;
  radios = make_radios(cfg);
  write_radio_table(cfg, radios);
  if any(strcmp(mode, {'all', 'data', 'paper'}))
    make_dataset(cfg, radios, 'raw');
    make_dataset(cfg, radios, 'symbols');
  end
  if any(strcmp(mode, {'all', 'figures'}))
    set_seed(cfg.seed + 1);
    make_figures(cfg, radios);
  end
  fprintf('\nDone in %.0f s. Output folder: %s\n', toc(t0), fullfile(pwd, cfg.out));
end

% =========================================================================
% 1. SETTINGS. "paper" = stated in the paper, "ours" = our own choice.
% =========================================================================
function cfg = settings(mode)
  cfg.out      = 'oracle_dataset';
  cfg.seed     = 2019;
  cfg.fs       = 5e6;          % paper: receiver sample rate
  cfg.fc       = 2.45e9;       % paper: centre frequency
  cfg.n_radio  = 16;           % paper: 16 X310 radios of the same model
  cfg.win      = 128;          % paper: samples per training window
  cfg.n_train  = 2000;         % windows per radio. paper: 200000
  cfg.n_val    = 100;          %                    paper: 10000
  cfg.n_test   = 500;          %                    paper: 50000
  if strcmp(mode, 'paper')
    cfg.n_train = 200000; cfg.n_val = 10000; cfg.n_test = 50000;
  end
  cfg.n_sym    = 13;           % ours: OFDM symbols after the preamble
  cfg.flen     = 320 + 80 * cfg.n_sym;             % 1360 samples per frame
  cfg.added_imrr_db = -13.5:-0.5:-21;   % paper, Sec. VI-B: 16 levels, 0.5 dB apart
  cfg.aug_noise_db  = [-25 -13];        % paper: added noise stays below -13 dB (lower end is ours)
  cfg.snr_air   = [20 25 30];           % paper, Sec. VI-B: average SNR levels
  cfg.snr_cable = 35;                   % ours
  cfg.chunk    = 500;                   % frames simulated at once (memory use)
end

function set_seed(s)
  if exist('OCTAVE_VERSION', 'builtin')
    rand('twister', s); randn('twister', s + 1);
  else
    rng(s, 'twister');
  end
end

% =========================================================================
% 2. THE RADIOS: small fixed flaws, the same for every frame of a radio
% =========================================================================
function r = make_radios(cfg)
% The paper does not list these values. The ranges are our choice.
  n = cfg.n_radio;
  u = @(lo, hi) lo + (hi - lo) * rand(n, 1);
  r.iq   = 10 .^ (u(-45, -35) / 20) .* exp(2i * pi * rand(n, 1));    % built-in IQ imbalance
  r.dc   = 10 .^ (u(-40, -30) / 20) .* exp(2i * pi * rand(n, 1));    % DC offset
  r.cfo  = u(-2.5, 2.5) * cfg.fc / 1e6;                              % carrier offset in Hz (2.5 ppm)
  r.pn   = u(0.5, 5);                                                % phase noise linewidth in Hz
  r.pa_p = u(2.0, 3.0);                                              % amplifier curve (Rapp model)
  r.pa_b = u(9, 11);                                                 % amplifier back-off in dB
  % the flaw that ORACLE adds on purpose: one IMRR level per radio
  ang = pi * mod((0:n-1)' * 0.618, 1);     % directions spread over a half turn (ours)
  r.added = 10 .^ (cfg.added_imrr_db(:) / 20) .* exp(1i * ang);
  % radio channel at the two places: fixed while the radio stays put
  for k = 1:n
    for place = 1:2
      r.h{k, place}   = multipath();
      r.snr(k, place) = cfg.snr_air(randi(numel(cfg.snr_air)));
    end
  end
end

function h = multipath()       % 6 echoes that fade out, shorter than the guard interval
  h = (randn(6, 1) + 1i * randn(6, 1)) .* exp(-(0:5)' / 1.2);
  h(1) = h(1) + 2;
  h = h / norm(h);
end

% =========================================================================
% 3. THE 802.11a FRAME: preamble (320 samples) + random QPSK OFDM symbols
% =========================================================================
function p = wifi()
  p.k = (-26:26)';                              % subcarrier numbers
  p.ltf = [1 1 -1 -1 1 1 -1 1 -1 1 1 1 1 1 1 -1 -1 1 1 -1 1 -1 1 1 1 1 0 ...
           1 -1 -1 1 1 -1 1 -1 1 -1 -1 -1 -1 -1 1 1 -1 -1 1 -1 1 -1 1 1 1 1]';
  stf = zeros(53, 1);
  stf([-24 -20 -16 -12 -8 -4 4 8 12 16 20 24] + 27) = [1 -1 1 -1 -1 1 -1 -1 1 1 1 1];
  p.stf = stf * (1 + 1i) * sqrt(13 / 6);
  p.pilot = [-21 -7 7 21]' + 27;  p.pilot_val = [1 1 1 -1]';
  p.data = setdiff((1:53)', [p.pilot; 27]);     % 48 data subcarriers
  p.bin = mod(p.k, 64) + 1;                     % position in the 64-point FFT
end

function t = ofdm(p, S)                         % one column per OFDM symbol
  X = zeros(64, size(S, 2));  X(p.bin, :) = S;
  t = ifft(X) * 64 / sqrt(52);
end

function x = make_frames(cfg, nf)               % one column per frame
  p = wifi();
  s = ofdm(p, p.stf);  l = ofdm(p, p.ltf);
  pre = [s; s; s(1:32); l(33:64); l; l];        % short + long training fields
  n = nf * cfg.n_sym;
  S = zeros(53, n);
  S(p.data, :) = (sign(rand(48, n) - 0.5) + 1i * sign(rand(48, n) - 0.5)) / sqrt(2);
  S(p.pilot, :) = repmat(p.pilot_val, 1, n);
  t = ofdm(p, S);
  t = [t(49:64, :); t];                         % guard interval in front
  x = [repmat(pre, 1, nf); reshape(t, 80 * cfg.n_sym, nf)];
end

% =========================================================================
% 4. TRANSMITTER, CHANNEL AND RECEIVER
% =========================================================================
function x = transmit(cfg, r, k, x, added)      % the hardware flaws of radio k
  e = r.iq(k) + added;
  x = x + e * conj(x);                          % IQ imbalance, paper Eq. (1)
  x = x + r.dc(k);                              % DC offset
  sat = 10 ^ (r.pa_b(k) / 20);  q = 2 * r.pa_p(k);
  x = x ./ (1 + (abs(x) / sat) .^ q) .^ (1 / q);                    % amplifier
  [n, m] = size(x);
  ph = cumsum(sqrt(2 * pi * r.pn(k) / cfg.fs) * randn(n, m));       % phase noise
  ph = ph + 2 * pi * r.cfo(k) / cfg.fs * repmat((0:n-1)', 1, m);    % carrier offset
  x = x .* exp(1i * (ph + repmat(2 * pi * rand(1, m), n, 1)));
end

function y = add_noise(x, snr_db)
  y = x + 10 ^ (-snr_db / 20) / sqrt(2) * (randn(size(x)) + 1i * randn(size(x)));
end

function Z = receive(cfg, y, track)
% Turns received frames into demodulated symbols (one column per frame).
% Start of the frame is assumed to be known.
  p = wifi();  nf = size(y, 2);  n = size(y, 1);
  l1 = y(193:256, :);  l2 = y(257:320, :);
  if track                                      % remove the carrier offset
    w = angle(sum(conj(l1) .* l2)) / 64;
    y = y .* exp(-1i * (0:n-1)' * w);
    l1 = y(193:256, :);  l2 = y(257:320, :);
  end
  F = fft((l1 + l2) / 2);                       % channel estimate from the long field
  L = p.ltf;  L(27) = 1;
  H = F(p.bin, :) .* repmat(L, 1, nf);
  t = reshape(y(321:end, :), 80, cfg.n_sym * nf);
  F = fft(t(17:80, :));
  E = F(p.bin, :) ./ H(:, repelem(1:nf, cfg.n_sym));               % remove the channel
  if track                                      % follow the leftover phase with the pilots
    a = angle(sum(E(p.pilot, :) .* repmat(p.pilot_val, 1, size(E, 2))));
    E = E .* repmat(exp(-1i * a), 53, 1);
  end
  Z = reshape(E(p.data, :), 48 * cfg.n_sym, nf);
end

% =========================================================================
% 5. THE DATASET
% raw/      windows of raw IQ samples (paper, Sec. IV)
%           train, val, test: place 1.  test_new_place: place 2
% symbols/  windows of demodulated symbols, with one added flaw per radio (Sec. V-VI)
%           train, val, test: cable.    test_place1 and test_place2: over the air
% =========================================================================
function make_dataset(cfg, r, kind)
  folder = fullfile(cfg.out, kind);
  if ~exist(folder, 'dir'), mkdir(folder); end
  if strcmp(kind, 'raw')
    parts = {'train', 'val', 'test', 'test_new_place'};
    count = [cfg.n_train, cfg.n_val, cfg.n_test, cfg.n_test];
    where = [1 1 1 2];                          % 1, 2 = place, 0 = cable
  else
    parts = {'train', 'val', 'test', 'test_place1', 'test_place2'};
    count = [cfg.n_train, cfg.n_val, cfg.n_test, cfg.n_test, cfg.n_test];
    where = [0 0 0 1 2];
  end
  N = cfg.n_radio * sum(count);
  fprintf('\n%s: %d windows of %d samples\n', kind, N, cfg.win);
  fx = npy_open(fullfile(folder, 'X.npy'), '<f4', [N, cfg.win, 2]);
  y = zeros(N, 1);  part = zeros(N, 1);  pos = 0;
  s1 = [0 0];  s2 = [0 0];                      % for the mean and spread of the training data
  for k = 1:cfg.n_radio
    for q = 1:numel(parts)
      left = count(q);
      while left > 0
        W = make_windows(cfg, r, k, kind, where(q), q == 1, left);
        m = size(W, 2);
        A = [reshape(real(W), 1, []); reshape(imag(W), 1, [])];   % I, Q, I, Q, ...
        fwrite(fx, A, 'float32', 0, 'ieee-le');
        if q == 1, s1 = s1 + sum(A, 2)';  s2 = s2 + sum(A .^ 2, 2)'; end
        y(pos + (1:m)) = k - 1;  part(pos + (1:m)) = q - 1;
        pos = pos + m;  left = left - m;
      end
    end
    fprintf('  radio %2d of %d done\n', k, cfg.n_radio);  drawnow();
  end
  fclose(fx);
  npy_vector(fullfile(folder, 'y.npy'), y);          % radio number, 0 to 15
  npy_vector(fullfile(folder, 'part.npy'), part);    % which part a window belongs to
  write_partition(fullfile(folder, 'partition.json'), parts, part);
  n = cfg.n_radio * cfg.n_train * cfg.win;  mu = s1 / n;  sd = sqrt(s2 / n - mu .^ 2);
  f = fopen(fullfile(folder, 'stats.json'), 'w');
  fprintf(f, '{"mean": [%.8g, %.8g], "std": [%.8g, %.8g]}\n', mu, sd);  fclose(f);
end

function W = make_windows(cfg, r, k, kind, place, is_train, want)
  if strcmp(kind, 'raw'), per = floor((cfg.flen - 79) / cfg.win);
  else, per = floor(48 * cfg.n_sym / cfg.win); end
  nf = min(cfg.chunk, ceil(want / per));
  x = make_frames(cfg, nf);
  if strcmp(kind, 'raw')
    x = transmit(cfg, r, k, x, 0);
    x = add_noise(filter(r.h{k, place}, 1, x), r.snr(k, place));
    start = randi([0 79], 1, nf);               % windows start anywhere, as in a real recording
  else
    x = transmit(cfg, r, k, x, r.added(k));
    if place == 0
      x = add_noise(x, cfg.snr_cable);
    else                                        % over the air: a new channel for every frame
      for j = 1:nf, x(:, j) = filter(multipath(), 1, x(:, j)); end
      x = add_noise(x, r.snr(k, place));
    end
    x = receive(cfg, x, true);
    if is_train                                 % the paper adds noise to the training data
      a = cfg.aug_noise_db(1) + diff(cfg.aug_noise_db) * rand(1, nf);
      x = x + repmat(10 .^ (a / 20) / sqrt(2), size(x, 1), 1) .* (randn(size(x)) + 1i * randn(size(x)));
    end
    start = zeros(1, nf);
  end
  idx = repmat((1:cfg.win * per)', 1, nf) + repmat(start + (0:nf-1) * size(x, 1), cfg.win * per, 1);
  W = reshape(x(idx), cfg.win, per * nf);
  W = W(:, 1:min(want, per * nf));
end

% ---- files --------------------------------------------------------------
function f = npy_open(name, type, shape)        % NumPy file, opened for writing
  f = fopen(name, 'w');
  if f < 0, error('Cannot write %s', name); end
  if numel(shape) == 1, s = sprintf('(%d,)', shape);
  else, s = ['(' strjoin(arrayfun(@(v) sprintf('%d', v), shape, 'UniformOutput', false), ', ') ')']; end
  h = sprintf('{''descr'': ''%s'', ''fortran_order'': False, ''shape'': %s, }', type, s);
  h = [h repmat(' ', 1, mod(-(10 + numel(h) + 1), 64)) char(10)];
  fwrite(f, [147 double('NUMPY') 1 0], 'uint8');
  fwrite(f, numel(h), 'uint16', 0, 'ieee-le');  fwrite(f, double(h), 'uint8');
end

function npy_vector(name, v)
  f = npy_open(name, '<i8', numel(v));  fwrite(f, v, 'int64', 0, 'ieee-le');  fclose(f);
end

function write_partition(name, parts, part)     % window numbers start at 0, as in Python
  f = fopen(name, 'w');  fprintf(f, '{');
  for q = 1:numel(parts)
    i = find(part == q - 1) - 1;
    fprintf(f, '"%s": [%d', parts{q}, i(1));  fprintf(f, ', %d', i(2:end));  fprintf(f, ']');
    if q < numel(parts), fprintf(f, ', '); end
  end
  fprintf(f, '}\n');  fclose(f);
end

function write_radio_table(cfg, r)
  f = fopen(fullfile(cfg.out, 'radios.csv'), 'w');
  fprintf(f, ['radio,builtin_imrr_db,dc_offset_db,carrier_offset_hz,phase_noise_hz,amp_p,amp_backoff_db,' ...
              'added_imrr_db,added_real,added_imag,snr_place1_db,snr_place2_db\n']);
  for k = 1:cfg.n_radio
    fprintf(f, '%d,%.2f,%.2f,%.1f,%.2f,%.2f,%.2f,%.1f,%.5f,%.5f,%d,%d\n', k - 1, 20 * log10(abs(r.iq(k))), ...
      20 * log10(abs(r.dc(k))), r.cfo(k), r.pn(k), r.pa_p(k), r.pa_b(k), 20 * log10(abs(r.added(k))), ...
      real(r.added(k)), imag(r.added(k)), r.snr(k, 1), r.snr(k, 2));
  end
  fclose(f);
end

% =========================================================================
% 6. THE FIGURES, in the layout of the paper
% =========================================================================
function make_figures(cfg, r)
  d = fullfile(cfg.out, 'figures');
  if ~exist(d, 'dir'), mkdir(d); end
  fprintf('\nfigures:\n');
  fig_recording(cfg, r, d);
  fig1_constellations(d);
  fig2_image(d);
  fig9_patterns(cfg, d);
  fig12_noise(cfg, d);
end

function f = new_figure(w, h)                   % size in inches
  f = figure('visible', 'off', 'color', 'w', 'units', 'pixels', 'position', [50 50 w*100 h*100], ...
             'paperunits', 'inches', 'papersize', [w h], 'paperposition', [0 0 w h]);
end

function save_figure(f, d, name)
  print(f, fullfile(d, name), '-dpng', '-r200');  close(f);  fprintf('  %s\n', name);
end

function fig_recording(cfg, r, d)               % spectrogram of three radios (not in the paper)
  n = round(1.6e-3 * cfg.fs);  us = 1e6 / cfg.fs;  mhz = cfg.fc / 1e6;
  f = new_figure(11, 6);
  if exist('viridis', 'file') || exist('viridis', 'builtin'), colormap(viridis(256)); else, colormap(parula(256)); end
  for j = 1:3
    x = zeros(n + 2 * cfg.flen, 1);  at = 150 + 420 * (j - 1);  st = [];
    while at < n
      x(at + (1:cfg.flen)) = make_frames(cfg, 1);
      st(end + 1) = at;  at = at + cfg.flen + 500 + randi([0 199]);
    end
    x = add_noise(transmit(cfg, r, j, x(1:n), 0), 30);
    win = 128;  hop = 8;  m = floor((n - win) / hop) + 1;
    w = 0.5 - 0.5 * cos(2 * pi * (0:win-1)' / (win - 1));
    S = x(repmat((1:win)', 1, m) + repmat((0:m-1) * hop, win, 1)) .* repmat(w, 1, m);
    P = 10 * log10(abs(fftshift(fft(S, 256), 1)) .^ 2 + 1e-12);
    v = sort(P(:));  lim = [v(round(0.15 * end)), v(round(0.998 * end))];
    tt = ((0:m-1) * hop + win / 2) * us;  ff = mhz + (-128:127) / 256 * cfg.fs / 1e6;
    axes('position', [0.08, 0.715 - 0.305 * (j - 1), 0.83, 0.27]);
    imagesc(tt, ff, P, lim);  axis xy;  hold on;
    for a = st * us
      b = min(a + cfg.flen * us, tt(end));  lo = mhz - 2.15;  hi = mhz + 2.15;
      plot([a b], [lo lo], 'k', 'linewidth', 1.5);  plot([a b], [hi hi], 'k', 'linewidth', 1.5);
      plot([a a], [lo hi], 'color', [0 .75 0], 'linewidth', 2.5);
      if a + cfg.flen * us < tt(end), plot([b b], [lo hi], 'color', [.9 0 0], 'linewidth', 2.5); end
    end
    set(gca, 'xlim', tt([1 end]), 'ylim', mhz + [-2.5 2.5], 'ytick', mhz + [-2 0 2], ...
        'yticklabel', {'2448', '2450', '2452'}, 'fontsize', 11, 'tickdir', 'out');
    text(tt(end) + 15, mhz, sprintf('Radio r%d', j), 'fontsize', 13, 'fontweight', 'bold');
    if j < 3, set(gca, 'xticklabel', {}); else, xlabel('Time (\mus)', 'fontsize', 12); end
    if j == 2, ylabel('Frequency (MHz)', 'fontsize', 12); end
  end
  save_figure(f, d, 'recording.png');
end

function fig1_constellations(d)                 % paper Figure 1: 16-QAM under three flaws
  g = [-3 -1 1 3] / sqrt(10);  [I, Q] = meshgrid(g, g);  ref = I(:) + 1i * Q(:);
  ph = 5 * pi / 180;                            % 2 dB and 10 degrees, shared between I and Q
  iq = 10 ^ (2/40) * exp(-1i * ph) * real(ref) + 1i * 10 ^ (-2/40) * exp(1i * ph) * imag(ref);
  s = ref(randi(16, 1600, 1));
  pn = s .* exp(1i * 2.2 * pi / 180 * randn(1600, 1));              % 2.2 degrees of phase noise
  a = abs(ref);  u = (0.706 * a) .^ 2;
  pa = ref ./ (1 + a .^ 4.6) .^ (1 / 4.6) .* exp(1i * 4.0033 * u ./ (1 + 9.104 * u));   % amplifier
  pts = {iq, pn, pa};  name = {'IQ imbalance', 'Phase noise', 'Nonlinear distortion'};
  f = new_figure(13, 4.6);
  for j = 1:3
    axes('position', [0.055 + 0.325 * (j - 1), 0.14, 0.275, 0.77]);  hold on;
    hr = plot(real(ref), imag(ref), 'rd', 'markersize', 5, 'markerfacecolor', 'r');
    hp = plot(real(pts{j}), imag(pts{j}), 'k+', 'markersize', 7, 'linewidth', 1.2);
    if j == 2, plot(real(ref), imag(ref), 'rd', 'markersize', 5, 'markerfacecolor', 'r'); end
    set(gca, 'xlim', [-1.38 1.38], 'ylim', [-1.38 1.38], 'xtick', -1:.5:1, 'ytick', -1:.5:1, 'box', 'on', ...
        'xgrid', 'on', 'ygrid', 'on', 'gridlinestyle', '-', 'fontsize', 11);
    xlabel('In-phase Amplitude', 'fontsize', 12);  ylabel('Quadrature Amplitude', 'fontsize', 12);
    title(name{j}, 'fontsize', 13);
    hl = legend([hp hr], {'Input symbols', 'Reference points'}, 'fontsize', 9);
    set(hl, 'units', 'normalized', 'position', [0.212 + 0.325 * (j - 1), 0.815, 0.118, 0.072]);
  end
  save_figure(f, d, 'fig1_flaws.png');
end

function fig2_image(d)                          % paper Figure 2: image rejection ratio (IMRR)
  N = 2 ^ 17;  fr = ((0:N-1)' - N/2) / N;  w0 = 0.23;
  db = interp1([0 .055 .10 1], [0 0 -60 -200], abs(fr - w0));
  x = ifft(ifftshift(10 .^ (db / 20) .* exp(2i * pi * rand(N, 1))));
  P1 = smooth_db(x + 0.10 * conj(x));           % 20 dB before correction
  P2 = smooth_db(x + 0.02 * conj(x));           % 34 dB after correction
  i = 1:50:N;  fr = fr(i);  P1 = P1(i);  P2 = P2(i);                % fewer points, cleaner lines
  c = median(P1(abs(fr - w0) < 0.04));  P1 = P1 - c;  P2 = P2 - c;
  a = median(P1(abs(fr + w0) < 0.04));  b = median(P2(abs(fr + w0) < 0.04));  lo = -46;
  f = new_figure(8, 4.4);  axes('position', [0 0 1 1]);  hold on;
  blue = [68 114 196] / 255;
  i = fr > .1 & P1 > lo;   plot(fr(i), P1(i), 'r', 'linewidth', 2.5);
  i = fr < -.1 & P1 > lo;  plot(fr(i), P1(i), 'color', blue, 'linewidth', 2.5);
  i = fr < -.1 & P2 > lo;  plot(fr(i), P2(i), '--', 'color', blue, 'linewidth', 2);
  plot([-.5 .44], [lo lo], 'k', 'linewidth', 2);  plot([0 0], [lo 13], 'k', 'linewidth', 2);
  tip(-.5, lo, '<', 8);  tip(.44, lo, '>', 8);  tip(0, 13, '^', 8);
  plot([-.25 w0 - .055], [0 0], 'k--', 'linewidth', 2);
  gap(-.185, a, 0);  gap(-.23, b, a);
  plot([-.335 -.236], [1 1] * (a + b) / 2, 'k--', 'linewidth', 1.3);
  text(-.2, a / 2, 'IMRR (dB)', 'horizontalalignment', 'right', 'fontsize', 14);
  text(-.43, (a + b) / 2, sprintf('Additional digital\nIQ imbalance\ncompensation'), 'horizontalalignment', 'center', 'fontsize', 13);
  text(.02, 12, 'Power', 'fontsize', 14);
  text(w0, 5, 'Wanted RF signal', 'horizontalalignment', 'center', 'fontsize', 14);
  text(.44, lo - 5, 'Frequency', 'horizontalalignment', 'right', 'fontsize', 14);
  axis([-.55 .47 lo - 9 16]);  axis off;
  save_figure(f, d, 'fig2_imrr.png');
end

function P = smooth_db(x)
  P = abs(fftshift(fft(x))) .^ 2;
  P = 10 * log10(conv(P, ones(401, 1) / 401, 'same') + 1e-30);
end

function gap(x, lo, hi)                         % double arrow
  plot([x x], [lo hi], 'k', 'linewidth', 1.5);
  tip(x, hi - 1, '^', 6);  tip(x, lo + 1, 'v', 6);
end

function tip(x, y, m, s)                        % arrow head
  plot(x, y, ['k' m], 'markersize', s, 'markerfacecolor', 'k');
end

function z = pattern(cfg, e, snr, air, nf, turn)
% Demodulated QPSK symbols of a radio whose only flaw is the IQ imbalance e
  x = make_frames(cfg, nf);  x = x + e * conj(x);
  if air, for j = 1:nf, x(:, j) = filter(multipath(), 1, x(:, j)); end, end
  z = receive(cfg, add_noise(x, snr), false);  z = z(:) * exp(1i * turn);
end

function fig9_patterns(cfg, d)                  % paper Figure 9: same flaw, same pattern
  e = [0.021+0.221i, -0.127-0.030i, 0.253-0.039i];    % chosen to match the paper's figure
  turn = [0.046 0 0];                                 % small phase turn seen in the first pattern
  r2 = 0.006 + 0.004i;                                % built-in difference of the second radio
  xl = {[-1.24 1.24], [-1.17 1.15], [-1.58 1.54]};  blue = [31 119 180] / 255;
  cfg.n_sym = 8;  cfg.flen = 320 + 80 * cfg.n_sym;
  f = new_figure(9.6, 5.8);
  for c = 1:3
    air  = pattern(cfg, e(c), 28, true, 1, turn(c));
    cab  = pattern(cfg, e(c), 31, false, 1, turn(c));
    cab2 = pattern(cfg, e(c) + r2, 31, false, 1, turn(c));
    sets = {air, cab; cab, cab2};
    names = {'r1_air_IQ#%d', 'r1_cable_IQ#%d'; 'r1_cable_IQ#%d', 'r2_cable_IQ#%d'};
    for q = 1:2
      axes('position', [0.08 + 0.305 * (c - 1), 0.53 - 0.46 * (q - 1), 0.305, 0.46]);  hold on;
      h1 = plot(real(sets{q, 1}), imag(sets{q, 1}), '.', 'color', 'r', 'markersize', 9);
      h2 = plot(real(sets{q, 2}), imag(sets{q, 2}), '.', 'color', blue, 'markersize', 9);
      set(gca, 'xlim', xl{c}, 'ylim', [-1.55 1.6], 'xtick', -1:1, 'ytick', -1:1, 'box', 'on', 'fontsize', 11);
      if c > 1, set(gca, 'yticklabel', {}); end
      if q == 1, set(gca, 'xticklabel', {}); end
      if c == 1 && q == 1, ylabel('Channel Invariant', 'fontsize', 13); end
      if c == 1 && q == 2, ylabel('Device Invariant', 'fontsize', 13); end
      legend([h1 h2], {sprintf(names{q, 1}, c), sprintf(names{q, 2}, c)}, 'location', 'east', 'fontsize', 9, 'interpreter', 'none');
    end
  end
  save_figure(f, d, 'fig9_patterns.png');
end

function fig12_noise(cfg, d)                    % paper Figure 12: how much noise the pattern takes
  z = pattern(cfg, 0.165-0.163i, 31, false, 6, 0);
  lab = {'(a) original', '(b) -17 dB noise', '(c) -9 dB noise'};  lev = [NaN -17 -9];
  f = new_figure(13, 4.2);
  for j = 1:3
    y = z;
    if j > 1  % Uniform noise, because the clouds in the paper's figure look square and shifted.
              % The paper's text says Gaussian. For that, replace rand by randn below.
      y = z + 10 ^ (lev(j) / 20) / sqrt(2) * (rand(size(z)) + 1i * rand(size(z)));
    end
    axes('position', [0.045 + 0.325 * (j - 1), 0.09, 0.28, 0.80]);
    plot(real(y), imag(y), 'r.', 'markersize', 3);
    set(gca, 'xlim', [-1.5 1.5], 'ylim', [-1.5 1.5], 'xtick', -1.5:.5:1.5, 'ytick', -1.5:.5:1.5, 'fontsize', 11);
    title(lab{j}, 'fontsize', 13);
  end
  save_figure(f, d, 'fig12_noise.png');
end
