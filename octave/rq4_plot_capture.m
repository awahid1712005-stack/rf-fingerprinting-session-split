function rq4_plot_capture(cap, ann, cfg, outFile)
%RQ4_PLOT_CAPTURE  Spectrogram of the recording with every transmission boxed,
%   in the style of the "WiFi signals" panel of the paper's Figure 2.
%   Black box: a device's data packet (green line = start, red line = end),
%   labelled with the device number. Grey dashed box: an access point's ACK.
fs  = cfg.captureRate;
fc0 = 2407e6 + 5e6*cfg.captureChannel;
d = find(~ann.isAck & ann.start > 1e-3, 1);
if isempty(d)
    d = find(~ann.isAck, 1);
end
n0 = max(1, ann.startSample(d) - round(10e-6*fs));
n1 = min(numel(cap), n0 + round(cfg.plotSpanUs*1e-6*fs) - 1);
x  = cap(n0:n1);

% spectrogram: 128-sample Hann windows, 16-sample hop, 256-point FFT
win = 128;  hop = 16;  nfft = 256;
wv  = 0.5 - 0.5*cos(2*pi*(0:win - 1).'/(win - 1));
nF  = floor((numel(x) - win)/hop) + 1;
idx = repmat((1:win).', 1, nF) + repmat((0:nF - 1)*hop, win, 1);
F   = fftshift(fft(x(idx).*repmat(wv, 1, nF), nfft), 1);
P   = 10*log10(abs(F).^2 + eps);
tUs  = ((n0 - 1) + (0:nF - 1)*hop + win/2)/fs*1e6;
fGHz = (fc0 + (-nfft/2:nfft/2 - 1)/nfft*fs)/1e9;
v = sort(P(:));
lims = [v(max(1, round(0.20*numel(v)))), v(round(0.999*numel(v)))];

fig = figure('visible', 'off', 'position', [100 100 820 440]);
imagesc(tUs, fGHz, P);
axis xy;
if exist('viridis', 'file') || exist('viridis', 'builtin')
    colormap(viridis(256));
else
    colormap(parula(256));
end
caxis(lims);
hold on;
t0 = (n0 - 1)/fs;  t1 = (n1 - 1)/fs;
for k = 1:numel(ann.start)
    ts = (ann.startSample(k) - 1)/fs;
    te = ts + ann.len20(k)/20e6;
    if te < t0 || ts > t1
        continue
    end
    fc = 2407e6 + 5e6*ann.channel(k);
    f1 = (fc - 10e6)/1e9;  f2 = (fc + 10e6)/1e9;
    if ann.isAck(k)
        rectangle('Position', [ts*1e6, f1, (te - ts)*1e6, f2 - f1], ...
                  'EdgeColor', [0.75 0.75 0.75], 'LineStyle', '--');
    else
        rectangle('Position', [ts*1e6, f1, (te - ts)*1e6, f2 - f1], 'EdgeColor', 'k', 'LineWidth', 1.3);
        line([ts ts]*1e6, [f1 f2], 'Color', [0 0.7 0], 'LineWidth', 1.6);
        line([te te]*1e6, [f1 f2], 'Color', [0.85 0 0], 'LineWidth', 1.6);
        text(ts*1e6, f2 + 0.002, sprintf('D%d', ann.device(k) - 1), 'Color', 'w', ...
             'FontSize', 8, 'VerticalAlignment', 'bottom');
    end
end
xlim([t0 t1]*1e6);
xlabel('Time (us)');
ylabel('Freq (GHz)');
title(sprintf('WiFi signals (simulated recording, session %d)', ann.session));
print(fig, outFile, '-dpng', '-r150');
close(fig);
end
