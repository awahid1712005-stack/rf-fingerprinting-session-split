function rq4_plot_capture(cap, ann, fcCapture, outFile, spanUs)
%RQ4_PLOT_CAPTURE  Spectrogram of the raw capture with every transmission boxed,
%   in the style of the "WiFi signals" panel of the paper's Figure 2.
%   cap        loaded IQ logger file (fields Fs, Waveform)
%   ann        annotations of that session, with StartSample (rq4_process_capture)
%   fcCapture  centre frequency of the capture (Hz)
%   outFile    PNG to write
%   spanUs     time span to show, in microseconds (default 400)
%
%   Black box: a device's packet (green line = start, red line = end).
%   Grey box: an AP's frame (ACK). The label is the device number.

if nargin < 5
    spanUs = 400;
end
x  = cap.Waveform;
fs = double(cap.Fs);

% Show a busy stretch: start just before the first device packet after 2 ms
sta = ann(ann.Role == "STA" & ann.StartTime > 2e-3, :);
if isempty(sta)
    sta = ann(ann.Role == "STA", :);
end
if isempty(sta)
    warning("RQ4:plot", "No device packets to plot.");
    return
end
n0 = max(1, sta.StartSample(1) - round(10e-6*fs));
n1 = min(numel(x), n0 + round(spanUs*1e-6*fs) - 1);
seg = double(x(n0:n1));

[S, F, T] = spectrogram(seg, hann(128), 112, 256, fs, "centered");
P = 10*log10(abs(S).^2 + eps);
v = sort(P(:));
lims = [v(max(1, round(0.20*numel(v)))), v(round(0.999*numel(v)))];

fig = figure("Color", "w", "Position", [100 100 820 440]);
imagesc(((n0 - 1)/fs + T)*1e6, (F + fcCapture)/1e9, P);
axis xy
colormap(fig, parula);
clim(lims);
xlabel("Time (\mus)");
ylabel("Freq (GHz)");
title("WiFi signals (simulated capture, session " + ann.Session(1) + ")");
hold on

t0 = (n0 - 1)/fs;
t1 = (n1 - 1)/fs;
for k = 1:height(ann)
    ts = (ann.StartSample(k) - 1)/fs;
    te = ts + ann.Duration(k);
    if te < t0 || ts > t1
        continue
    end
    f1 = (ann.CenterFrequencyHz(k) - ann.BandwidthHz(k)/2)/1e9;
    f2 = (ann.CenterFrequencyHz(k) + ann.BandwidthHz(k)/2)/1e9;
    if ann.Role(k) == "STA"
        rectangle("Position", [ts*1e6, f1, (te - ts)*1e6, f2 - f1], "EdgeColor", "k", "LineWidth", 1.3);
        plot([ts ts]*1e6, [f1 f2], "-", "Color", [0 0.7 0], "LineWidth", 1.5);
        plot([te te]*1e6, [f1 f2], "-", "Color", [0.85 0 0], "LineWidth", 1.5);
        text(ts*1e6, f2, " D" + (ann.Radio(k) - 1), "Color", "w", "FontSize", 8, ...
            "VerticalAlignment", "bottom", "Clipping", "on");
    else
        rectangle("Position", [ts*1e6, f1, (te - ts)*1e6, f2 - f1], ...
            "EdgeColor", [0.6 0.6 0.6], "LineStyle", "--");
    end
end
xlim([t0 t1]*1e6);
exportgraphics(fig, outFile, Resolution=150);
close(fig);
end
