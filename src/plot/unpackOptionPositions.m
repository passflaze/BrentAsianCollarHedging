function [optMatrix, optLabels] = unpackOptionPositions(results)
% UNPACKOPTIONPOSITIONS Converts the daily cell column of option position
% tables (results.options) into a dense [nDates x nUniqueOptions] matrix
% aligned across time, along with readable legend labels.

    nDates  = height(results);
    optCell = results.options;

    % 1. Collect all unique (option_ticker, option_type) pairs across the backtest
    allLabels = strings(0, 1);
    for t = 1:nDates
        tbl = optCell{t};
        if ~isempty(tbl)
            dayLabels = string(tbl.option_ticker) + " (" + string(tbl.option_type) + ")";
            allLabels = [allLabels; dayLabels]; 
        end
    end

    optLabels = unique(allLabels, 'stable');
    nOpts     = numel(optLabels);
    optMatrix = zeros(nDates, nOpts);

    if nOpts == 0
        return;
    end

    % 2. Populate quantity matrix day by day
    for t = 1:nDates
        tbl = optCell{t};
        if ~isempty(tbl)
            dayLabels = string(tbl.option_ticker) + " (" + string(tbl.option_type) + ")";
            [~, colIdx] = ismember(dayLabels, optLabels);
            for k = 1:height(tbl)
                optMatrix(t, colIdx(k)) = optMatrix(t, colIdx(k)) + tbl.quantity(k);
            end
        end
    end

    % Preserve NaNs for unexecuted dates if the backtest stopped early
    unrunMask = isnan(results.collarPrice);
    optMatrix(unrunMask, :) = NaN;
end