function rq4_write_npy(file, A, dtype)
%RQ4_WRITE_NPY  Save an array as a NumPy .npy file (readable with numpy.load).
%   dtype: 'float32', 'float64', 'int64', 'uint8' or 'complex64'.
%   The NumPy shape is size(A); a column vector becomes a 1-D array.
switch dtype
    case 'float32',   descr = '<f4';  prec = 'float32';
    case 'float64',   descr = '<f8';  prec = 'float64';
    case 'int64',     descr = '<i8';  prec = 'int64';
    case 'uint8',     descr = '|u1';  prec = 'uint8';
    case 'complex64', descr = '<c8';  prec = 'float32';
    otherwise, error('rq4_write_npy: unknown dtype %s', dtype);
end
sz = size(A);
if numel(sz) == 2 && sz(2) == 1
    sz = sz(1);
end
if numel(sz) == 1
    shape = sprintf('(%d,)', sz);
else
    shape = ['(' sprintf('%d, ', sz(1:end - 1)) sprintf('%d)', sz(end))];
end
header = sprintf('{''descr'': ''%s'', ''fortran_order'': False, ''shape'': %s, }', descr, shape);
pad = 64 - mod(10 + numel(header) + 1, 64);
header = [header repmat(' ', 1, mod(pad, 64)) sprintf('\n')];
% NumPy expects C order (last index fastest): reverse the dimensions first
if numel(size(A)) > 2 || size(A, 2) > 1
    A = permute(A, ndims(A):-1:1);
end
A = A(:);
if strcmp(dtype, 'complex64')
    A = [real(A).'; imag(A).'];
    A = A(:);
end
fid = fopen(file, 'w', 'ieee-le');
fwrite(fid, uint8([147, double('NUMPY'), 1, 0]), 'uint8');
fwrite(fid, numel(header), 'uint16');
fwrite(fid, header, 'char');
fwrite(fid, A, prec);
fclose(fid);
end
