function x = rq4_wifi_packet(o, numDataSymbols)
%RQ4_WIFI_PACKET  One 802.11a/g (Non-HT) packet at 20 MS/s, unit power.
%   L-STF (160) + L-LTF (160) + L-SIG (80, BPSK) + data symbols (80 each,
%   16-QAM) with the 802.11 pilots and pilot polarity. The payload bits are
%   random (no channel coding), which does not change how the waveform looks.
syms = cell(1, numDataSymbols + 1);
for n = 0:numDataSymbols
    X = zeros(64, 1);
    if n == 0
        X(o.data + 33) = 2*(rand(48, 1) > 0.5) - 1;                 % L-SIG: BPSK
    else
        lv = [-3 -1 1 3];
        X(o.data + 33) = (lv(randi(4, 48, 1)) + 1i*lv(randi(4, 48, 1))).'/sqrt(10);  % 16-QAM
    end
    X(o.pilot + 33) = o.polarity(n + 1)*o.pilotValues;
    t = ifft(ifftshift(X))*64/sqrt(52);
    syms{n + 1} = [t(49:64); t];                                    % 16-sample cyclic prefix
end
x = [o.lstf; o.lltf; vertcat(syms{:})];
end
