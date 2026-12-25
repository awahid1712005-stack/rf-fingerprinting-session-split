function rq4_write_csv(file, header, M)
%RQ4_WRITE_CSV  Write a numeric matrix with a header line.
fid = fopen(file, 'w');
fprintf(fid, '%s\n', strjoin(header, ','));
fmt = [strjoin(repmat({'%.10g'}, 1, numel(header)), ',') '\n'];
fprintf(fid, fmt, M.');
fclose(fid);
end
