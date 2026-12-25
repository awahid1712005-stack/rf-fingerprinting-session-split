function S = rq4_slice(pkt, sliceLen, stride)
%RQ4_SLICE  Paper Figure 2, step 3: slicing.
%   Cuts one packet into overlapping fixed-length windows for the CNN.
%   pkt       packet IQ (complex column), e.g. from rq4_partial_equalize
%   sliceLen  window length (the paper's baseline uses 198)
%   stride    step between windows (the paper slides by 1 when training,
%             keeping a random fraction of slices; 16 is used for testing)
%   S         numSlices x sliceLen x 2 single array (I, Q)
%
%   The classifier labels a packet by adding up the softmax outputs of all
%   its slices and taking the largest (soft voting).

pkt = pkt(:);
starts = 1:stride:(numel(pkt) - sliceLen + 1);
S = zeros(numel(starts), sliceLen, 2, "single");
for i = 1:numel(starts)
    s = pkt(starts(i) + (0:sliceLen - 1));
    S(i, :, 1) = real(s);
    S(i, :, 2) = imag(s);
end
end
