function dataset = addFuturesData(dataset, fileName, sheetF1)
% ADDFUTURESDATA Integrates additional futures market data (settlement, bid, ask)
% omitted from the initial dataset, reading them from an Excel file.
%
% On coincident dates, precedence is explicitly given to the initial dataset,
% as it already aggregates aligned market information (SOFR curve, options, etc.);
% preserving it ensures internal consistency and improves numerical stability.
%
% Inputs:
%   dataset  - Struct containing dataset.futures.F1 table
%   fileName - Path to the Excel file containing the missing futures data (string/char)
%   sheetF1  - Excel sheet name for F1  
%
% Output:
%   dataset  - Updated dataset struct with merged and chronologically sorted futures tables


    % 1. Table extraction from excel file
    F1_new = readtable(fileName, 'Sheet', sheetF1);

    % 2. Order alignment of columns 
    oldNames = {'settlement', 'bid', 'ask'};
    newNames = {'underlying_settlement', 'underlying_bid', 'underlying_ask'};
    F1_new = renamevars(F1_new, oldNames, newNames);

    F1_new = F1_new(:, dataset.futures.F1.Properties.VariableNames);

    % 3. Keep only dates of the excel files not present in the already
    % existing dataset
    maskF1 = ~ismember(F1_new.date, dataset.futures.F1.date);

    % 4. Concatenation of data, giving precedence to older dataset
    dataset.futures.F1 = [dataset.futures.F1; F1_new(maskF1, :)];

    % 5. Date sorting
    dataset.futures.F1 = sortrows(dataset.futures.F1, 'date');
end