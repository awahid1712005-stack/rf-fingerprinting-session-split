function s = rq4_json(v)
%RQ4_JSON  Minimal JSON text for structs, numbers, logicals, text and cells.
if isstruct(v)
    if numel(v) ~= 1
        parts = cell(1, numel(v));
        for i = 1:numel(v), parts{i} = rq4_json(v(i)); end
        s = ['[' strjoin(parts, ', ') ']'];
        return
    end
    f = fieldnames(v);
    parts = cell(1, numel(f));
    for i = 1:numel(f)
        parts{i} = sprintf('"%s": %s', f{i}, rq4_json(v.(f{i})));
    end
    s = ['{' strjoin(parts, ', ') '}'];
elseif ischar(v)
    s = ['"' strrep(strrep(v, '\', '\\'), '"', '\"') '"'];
elseif iscell(v)
    parts = cell(1, numel(v));
    for i = 1:numel(v), parts{i} = rq4_json(v{i}); end
    s = ['[' strjoin(parts, ', ') ']'];
elseif islogical(v) && isscalar(v)
    if v, s = 'true'; else, s = 'false'; end
elseif isnumeric(v) || islogical(v)
    v = double(v);
    parts = cell(1, numel(v));
    for i = 1:numel(v)
        if isnan(v(i)), parts{i} = 'null'; else, parts{i} = sprintf('%.10g', v(i)); end
    end
    if isscalar(v), s = parts{1}; else, s = ['[' strjoin(parts, ', ') ']']; end
else
    s = 'null';
end
end
