function dataset = prepareDataset(config)
% PREPAREDATASET Loads raw market data from a Parquet file and builds the
% cleaned dataset required for calibration, pricing, and backtesting.
%
% The function:
%   1. Filters raw records within the configured backtest date range.
%   2. Cleans and filters option quotes for both futures legs based on
%      validity and minimum mid-price liquidity thresholds.
%   3. Extracts unique, validated futures price series (settlement, bid, ask)
%      for Leg 1 (F1) and Leg 2 (F2).
%   4. Extracts daily SOFR rates and converts percentage quotes to decimals.
%   5. Constructs the Asian fixing calendar with the front-to-second leg roll
%      occurring after the second-to-last fixing before front-month expiry.
%
% Input:
%   config  - Struct of dataset configuration parameters:
%               .inputFile       - Path to the input Parquet market data file
%               .startDate       - Backtest start date (datetime)
%               .endDate         - Backtest end date (datetime)
%               .leg1            - Contract code for the front futures leg
%               .leg2            - Contract code for the second futures leg
%               .minOptionMid    - Minimum option mid-price threshold for filtering
%               .fixingDates     - Vector of Asian collar fixing dates (datetime)
%               .frontExpiryDate - Expiry date of the front futures contract (datetime)
%
% Output:
%   dataset - Struct containing processed market tables:
%               .options        - Cleaned and sorted option quotes for both legs
%               .futures        - Struct with validated time series .F1 and .F2
%               .sofr           - Table of daily SOFR rates in decimal form
%               .fixingCalendar - Table mapping each fixingDate to legIndex (1 or 2)

    %% 1. Load Raw Data and Filter Date Window

    data = parquetread(config.inputFile);
    data = data(data.date >=config.startDate & data.date <= config.endDate, :);

    %% 2. Filter and Clean Option Quotes

    leg1 = data(string(data.future_contract_code) == config.leg1, :);
    leg2 = data(string(data.future_contract_code) == config.leg2, :);

    options = [leg1; leg2];

    options.mid = (options.option_bid + options.option_ask)/2;
    options.spread = options.option_ask - options.option_bid;

    spreadRel = options.spread./options.mid;

    % Validity and liquidity filters
    valid = ...
        isfinite(options.option_bid) & ...
        isfinite(options.option_ask) & ...
        isfinite(options.strike) & ...
        isfinite(options.underlying_settlement) & ...
        options.option_bid >= 0 & ...
        options.option_ask >= options.option_bid & ...
        options.strike > 0 & ...
        options.underlying_settlement > 0 & ...
        options.mid > config.minOptionMid & ...
        isfinite(spreadRel) & ...
        spreadRel >= 0 & ...
        ~isnat(options.date) & ...
        ~isnat(options.expiration) & ...
        options.expiration > options.date;

    options = options(valid, :);

    options = sortrows(options, ...
        {'date', 'future_contract_code', 'strike'});
    
    %% 3. Extract Futures Settlements

    cols = {'date', 'underlying_settlement', ...
            'underlying_bid', 'underlying_ask'};
    
    F1 = unique(leg1(:, cols), 'rows');
    F2 = unique(leg2(:, cols), 'rows');
    
    valid1 = isfinite(F1.underlying_settlement) & ...
             isfinite(F1.underlying_bid) & ...
             isfinite(F1.underlying_ask) & ...
             F1.underlying_settlement > 0 & ...
             F1.underlying_bid > 0 & ...
             F1.underlying_ask >= F1.underlying_bid;
    
    valid2 = isfinite(F2.underlying_settlement) & ...
             isfinite(F2.underlying_bid) & ...
             isfinite(F2.underlying_ask) & ...
             F2.underlying_settlement > 0 & ...
             F2.underlying_bid > 0 & ...
             F2.underlying_ask >= F2.underlying_bid;
    
    F1 = sortrows(F1(valid1, :), 'date');
    F2 = sortrows(F2(valid2, :), 'date');

    dataset.futures.F1 = F1;
    dataset.futures.F2 = F2;

    %% 4. Extract SOFR Rates

    sofr = unique(data(:, {'date','sofr_rate'}), 'rows');

    sofr = sofr(isfinite(sofr.sofr_rate), :);

    assert(numel(unique(sofr.date)) == height(sofr), ...
        'Conflicting SOFR rates on the same date');

    sofr = sortrows(sofr, 'date');

    % Convert percentage quotes to decimal rates
    sofr.sofr_rate = sofr.sofr_rate / 100;


    %% 5. Build Fixing Calendar

    fixingDates = sort(config.fixingDates(:));

    beforeExpiry = fixingDates( ...
        fixingDates < config.frontExpiryDate);

    assert(numel(beforeExpiry) >= 2, ...
        'Insufficient fixing dates before expiry');

    % Second-to-last fixing before front-month expiry
    lastLeg1Date = beforeExpiry(end-1);

    legIndex = ones(length(fixingDates), 1);

    % Switch to second future after the roll
    legIndex(fixingDates > lastLeg1Date) = 2;

    fixingCalendar = table(fixingDates, legIndex, ...
        'VariableNames', {'fixingDate','legIndex'});

    %% 6. Store Processed Data

    dataset.options = options;
    dataset.sofr = sofr;
    dataset.fixingCalendar = fixingCalendar;

end