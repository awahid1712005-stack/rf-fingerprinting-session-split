function tx = rq4_schedule(cfg, sess)
%RQ4_SCHEDULE  When every packet is sent, channel by channel.
%   A simple CSMA/CA model: on each channel the devices always have a packet
%   waiting. After the channel goes quiet, each waiting device draws a random
%   backoff and the shortest one sends. The access point answers each data
%   packet with an ACK after SIFS. Collisions are not modelled.
%   tx has one entry per transmission (data packets and ACKs).
nD = cfg.numDevices;
lenData = 400 + 80*cfg.dataSymbols;      % samples at 20 MS/s
lenAck  = 400 + 80*cfg.ackSymbols;
start = []; len20 = []; radio = []; device = []; isAck = []; channel = [];
for ci = 1:numel(cfg.channels)
    c = cfg.channels(ci);
    devs = find(sess.deviceChannel == c);
    if isempty(devs)
        continue
    end
    apRadio = nD + ci;
    sent = zeros(size(devs));
    t = 0.5e-3 + 50e-6*rand;                 % channels start at slightly different times
    while any(sent < cfg.packetsPerSession)
        waiting = find(sent < cfg.packetsPerSession);
        backoff = randi([0 cfg.cwMin], numel(waiting), 1);
        [m, i] = min(backoff);
        w = waiting(i);
        tData = t + cfg.difs + m*cfg.slot;
        tAck  = tData + lenData/20e6 + cfg.sifs;
        start   = [start; tData; tAck];                    %#ok<AGROW>
        len20   = [len20; lenData; lenAck];                %#ok<AGROW>
        radio   = [radio; devs(w); apRadio];               %#ok<AGROW>
        device  = [device; devs(w); 0];                    %#ok<AGROW>
        isAck   = [isAck; false; true];                    %#ok<AGROW>
        channel = [channel; c; c];                         %#ok<AGROW>
        t = tAck + lenAck/20e6;
        sent(w) = sent(w) + 1;
    end
end
[start, order] = sort(start);
tx.start   = start;
tx.len20   = len20(order);
tx.radio   = radio(order);
tx.device  = device(order);
tx.isAck   = logical(isAck(order));
tx.channel = channel(order);
tx.duration = max(tx.start + tx.len20/20e6) + 0.5e-3;
end
