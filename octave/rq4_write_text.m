function rq4_write_text(file, txt)
fid = fopen(file, 'w');
fprintf(fid, '%s', txt);
fclose(fid);
end
