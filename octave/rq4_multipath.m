function h = rq4_multipath(delaySpreadNs, fs)
%RQ4_MULTIPATH  Random multipath channel: exponential power delay profile,
%   Rayleigh taps at the sample spacing, unit energy.
tau = (delaySpreadNs(1) + diff(delaySpreadNs)*rand)*1e-9;
k = (0:max(1, ceil(5*tau*fs))).';
p = exp(-k/(tau*fs));
p = p/sum(p);
h = sqrt(p/2).*(randn(size(k)) + 1i*randn(size(k)));
h = h/norm(h);
end
