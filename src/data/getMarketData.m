function market = getMarketData(dataset, valuationDate, config)
% GETMARKETDATA Extracts all market data available strictly prior to
% valuationDate (i.e., up to t-1) to prevent look-ahead bias in calibration,
% pricing, and hedging routines.
%
% Inputs:
%   dataset       - Struct containing cleaned tables:
%                     .futures.F1, .futures.F2 (columns: date, underlying_settlement, ...)
%                     .options (columns: date, option_ticker, strike, expiration, ...)
%                     .sofr (columns: date, rate)
%                     .fixingCalendar (columns: fixingDate, legIndex)
%   valuationDate - Current valuation date t (datetime)
%   config        - Struct with contract settings:
%                     .leg1, .leg2 (string/char tickers)
%                     .fixingStart, .fixingEnd (datetime)
%
% Output:
%   market        - Struct containing the t-1 market snapshot:
%                     .ValuationDate   - Current valuation date t
%                     .DataDate        - Effective market data date (t-1, latest available < t)
%                     .F1, .F2         - Latest available settlement prices for leg 1 & leg 2
%                     .FuturesHistory  - Struct with .F1 and .F2 tables strictly prior to t
%                     .OptionsLeg1/2   - Option chains on DataDate for leg 1 & leg 2
%                     .SofrRate        - Latest available SOFR rate strictly prior to t
%                     .realizedFixings - Arithmetic average of realized fixings up to t-1
%                     .nRealized       - Number of realized fixings up to t-1

    market.ValuationDate = valuationDate;

    % 1. Filter futures history strictly before valuationDate (< t, i.e., up to t-1)
    % Using '<' instead of '== t-1' automatically handles weekends and holidays.
    F1_hist = dataset.futures.F1(dataset.futures.F1.date <= valuationDate, :);
    F2_hist = dataset.futures.F2(dataset.futures.F2.date <= valuationDate, :);

    if isempty(F1_hist) || isempty(F2_hist)
        error('No futures data available prior to %s.', string(valuationDate));
    end

    % Sort chronologically and store full t-1 history for correlation estimation
    F1_hist = sortrows(F1_hist, 'date');
    F2_hist = sortrows(F2_hist, 'date');
    market.FuturesHistory.F1 = F1_hist;
    market.FuturesHistory.F2 = F2_hist;

    % Extract the latest available settlement prices (at t-1)
    market.F1 = F1_hist.underlying_settlement(end);
    market.F2 = F2_hist.underlying_settlement(end);
    market.F1_bid = F1_hist.underlying_bid(end);
    market.F1_ask = F1_hist.underlying_ask(end);
    market.F2_bid = F2_hist.underlying_bid(end);
    market.F2_ask = F2_hist.underlying_ask(end);
    dataDate  = max(F1_hist.date(end), F2_hist.date(end));
    market.DataDate = dataDate;

    % 2. Extract option chains on the latest available market date (t-1)
    isLeg1 = (string(dataset.options.future_contract_code) == string(config.leg1)) ...
             & (dataset.options.date == dataDate);
    isLeg2 = (string(dataset.options.future_contract_code) == string(config.leg2)) ...
             & (dataset.options.date == dataDate);

    market.OptionsLeg1 = dataset.options(isLeg1, :);
    market.OptionsLeg2 = dataset.options(isLeg2, :);

    % 3. Extract latest available SOFR rate strictly prior to valuationDate
    sofr_hist = dataset.sofr(dataset.sofr.date <= valuationDate & isfinite(dataset.sofr.sofr_rate), :);
    if isempty(sofr_hist)
        error('No SOFR rate available prior to %s.', string(valuationDate));
    end
    [~, idx_sofr]   = max(sofr_hist.date);
    market.SofrRate = sofr_hist.sofr_rate(idx_sofr);

    % 4. Compute realized fixings if we have entered (or passed) the averaging window
    if valuationDate >= config.fixingStart
        % Select all fixing dates strictly prior to valuationDate
        fc = dataset.fixingCalendar(dataset.fixingCalendar.fixingDate <= valuationDate, :);
        nRealized = height(fc);

        if nRealized > 0
            % Separate realized fixing dates by leg
            datesLeg1 = fc.fixingDate(fc.legIndex == 1);
            datesLeg2 = fc.fixingDate(fc.legIndex == 2);

            % Match fixing dates against the t-1 futures history using ismember
            maskF1 = ismember(F1_hist.date, datesLeg1);
            maskF2 = ismember(F2_hist.date, datesLeg2);

            sumF1 = sum(F1_hist.underlying_settlement(maskF1));
            sumF2 = sum(F2_hist.underlying_settlement(maskF2));

            % Arithmetic average of all realized fixings so far
            market.realizedFixings = (sumF1 + sumF2) / nRealized;
            market.nRealized       = nRealized;
        else
            market.realizedFixings = 0;
            market.nRealized       = 0;
        end
    else
        market.realizedFixings = 0;
        market.nRealized       = 0;
    end
end