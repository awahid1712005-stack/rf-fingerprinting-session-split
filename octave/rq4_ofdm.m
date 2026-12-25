function o = rq4_ofdm()
%RQ4_OFDM  Constants of the 802.11a/g (Non-HT) OFDM signal at 20 MS/s.
%   Frequency-domain vectors are 64 bins, subcarrier k at index k+33.
o.fs = 20e6;
o.used  = [-26:-1, 1:26];
o.pilot = [-21 -7 7 21];
o.data  = setdiff(o.used, o.pilot);
o.pilotValues = [1 1 1 -1];
o.polarity = [1 1 1 1 -1 -1 -1 1 -1 -1 -1 -1 1 1 -1 1 -1 -1 1 1 -1 1 1 -1 1 1 1 1 1 1 -1 1 ...
              1 1 -1 1 1 -1 -1 1 1 1 -1 1 -1 -1 -1 1 -1 1 -1 -1 1 -1 -1 1 1 1 1 1 -1 -1 1 ...
              1 -1 -1 1 -1 1 -1 1 1 -1 -1 -1 1 1 -1 -1 -1 -1 1 -1 -1 1 -1 1 1 1 1 -1 1 -1 1 ...
              -1 1 -1 -1 -1 -1 -1 1 -1 1 1 -1 1 -1 1 1 1 -1 -1 1 -1 -1 -1 1 1 1 -1 -1 -1 -1 -1 -1 -1];

% L-STF: 12 subcarriers, repeats every 16 samples, 160 samples long
S = zeros(64, 1);
kS = [-24 -20 -16 -12 -8 -4 4 8 12 16 20 24];
vS = [1+1i, -1-1i, 1+1i, -1-1i, -1-1i, 1+1i, -1-1i, -1-1i, 1+1i, 1+1i, 1+1i, 1+1i];
S(kS + 33) = sqrt(13/6)*vS;
stf64 = rq4_to_time(S);
o.lstf = stf64(mod(0:159, 64) + 1);

% L-LTF: 32-sample guard + two 64-sample symbols
L = zeros(64, 1);
L(o.used + 33) = [1 1 -1 -1 1 1 -1 1 -1 1 1 1 1 1 1 -1 -1 1 1 -1 1 -1 1 1 1 1 ...
                  1 -1 -1 1 1 -1 1 -1 1 -1 -1 -1 -1 -1 1 1 -1 -1 1 -1 1 -1 1 1 1 1];
o.ltfFreq = L;
o.ltf64 = rq4_to_time(L);
o.lltf  = [o.ltf64(33:64); o.ltf64; o.ltf64];
end

function x = rq4_to_time(X)
% 64 bins (index k+33) -> 64 time samples with unit average power for 52 used subcarriers
x = ifft(ifftshift(X(:)))*64/sqrt(52);
end
