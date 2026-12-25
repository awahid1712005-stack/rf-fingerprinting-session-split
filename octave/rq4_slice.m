function S = rq4_slice(pkt, sliceLen, stride)
%RQ4_SLICE  Paper Figure 2, step 3: slicing.
%   Cuts one packet into overlapping windows for the CNN.
%   S is numSlices x sliceLen x 2 (I, Q). The classifier labels a packet by
%   adding the softmax outputs of all its slices (soft voting).
pkt = pkt(:);
starts = 1:stride:(numel(pkt) - sliceLen + 1);
S = zeros(numel(starts), sliceLen, 2, 'single');
for i = 1:numel(starts)
    s = pkt(starts(i) + (0:sliceLen - 1));
    S(i, :, 1) = real(s);
    S(i, :, 2) = imag(s);
end
end
