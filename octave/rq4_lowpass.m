function h = rq4_lowpass(fs, cutoff, halfLen)
%RQ4_LOWPASS  Windowed-sinc low-pass FIR (Hamming window), unit DC gain,
%   2*halfLen+1 taps, delay halfLen samples. No toolbox needed.
n = (-halfLen:halfLen).';
f = cutoff/fs;
h = 2*f*ones(size(n));
nz = n ~= 0;
h(nz) = sin(2*pi*f*n(nz))./(pi*n(nz));
w = 0.54 + 0.46*cos(pi*n/halfLen);
h = h.*w;
h = h/sum(h);
end
