function oracle_view(radio)
% ORACLE_VIEW  Opens everything that oracle_simulate made.
%   oracle_view        all figures, the radio table and the data of radio 0
%   oracle_view(5)     the same, with the data of radio 5 (0 to 15)
  if nargin < 1, radio = 0; end
  d = 'oracle_dataset';
  if ~exist(d, 'dir'), error('Folder oracle_dataset not found. Use cd to go to the folder that contains it.'); end
  if ~any(radio == 0:15), error('The radio number must be 0 to 15.'); end

  % 1. the saved figures, one window each
  p = dir(fullfile(d, 'figures', '*.png'));
  for i = 1:numel(p)
    im = imread(fullfile(d, 'figures', p(i).name));
    s = min(1, 1100 / size(im, 2));
    figure('name', p(i).name, 'numbertitle', 'off', 'position', [40+30*i 40+20*i size(im,2)*s size(im,1)*s]);
    axes('position', [0 0 1 1]);  image(im);  axis off;  axis image;
  end

  % 2. the flaws of the radios
  fprintf('\n%s\n', fileread(fullfile(d, 'radios.csv')));

  % 3. the data of one radio
  kinds = {'raw', 'symbols'};
  for q = 1:2
    if ~exist(fullfile(d, kinds{q}, 'X.npy'), 'file'), continue; end
    y = read_npy(fullfile(d, kinds{q}, 'y.npy'), 1, inf);
    part = read_npy(fullfile(d, kinds{q}, 'part.npy'), 1, inf);
    row = find(y == radio & part == 2, 1);                 % first test window of this radio
    fprintf('%s: %d windows, showing window %d (radio %d, test)\n', kinds{q}, numel(y), row - 1, radio);
    if q == 1
      x = read_npy(fullfile(d, 'raw', 'X.npy'), row, 1);
      figure('name', sprintf('raw: radio %d', radio), 'numbertitle', 'off');
      subplot(2, 1, 1);  plot(1:128, x(1, :), 'b');  ylabel('I');  xlim([1 128]);
      title(sprintf('One raw window (test set), radio %d', radio));
      subplot(2, 1, 2);  plot(1:128, x(2, :), 'r');  ylabel('Q');  xlim([1 128]);  xlabel('Sample');
    else
      x = read_npy(fullfile(d, 'symbols', 'X.npy'), row, 20);   % 20 windows, so the pattern is clear
      figure('name', sprintf('symbols: radio %d', radio), 'numbertitle', 'off');
      plot(x(1, :), x(2, :), 'r.', 'markersize', 5);  axis([-1.5 1.5 -1.5 1.5]);  axis square;  grid on;
      xlabel('In-phase Amplitude');  ylabel('Quadrature Amplitude');
      title(sprintf('Pattern of radio %d (20 test windows)', radio));
    end
  end
end

function v = read_npy(name, row, n)
% Reads n rows of a file made by oracle_simulate, starting at the given row.
  f = fopen(name, 'r');  fseek(f, 8, 'bof');  h = fread(f, 1, 'uint16', 0, 'ieee-le');
  isfloat32 = ~isempty(strfind(char(fread(f, h, 'uint8')'), '<f4'));
  if isfloat32
    fseek(f, 10 + h + (row - 1) * 128 * 2 * 4, 'bof');
    v = fread(f, [2, 128 * n], 'single', 0, 'ieee-le');    % row 1 = I, row 2 = Q
  else
    v = fread(f, inf, 'int64', 0, 'ieee-le');
  end
  fclose(f);
end
