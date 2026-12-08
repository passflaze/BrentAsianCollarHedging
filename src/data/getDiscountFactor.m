function DiscountFactor = getDiscountFactor(sofr_rates, valuation_date, target_date)
% GETDISCOUNTFACTOR Computes the discount factor D(valuation_date, target_date)
% using the ACT/365 day-count convention and continuous compounding.
%
% Inputs:
%   sofr_rates     - Table with columns: date (datetime), sofr_rate (annualized rate in decimals, e.g., 0.015)
%   valuation_date - Valuation date t (datetime)
%   target_date    - Maturity/settlement date T (datetime)
%
% Output:
%   DiscountFactor - Discount factor D(t, T)

    if target_date < valuation_date
        error('target_date deve essere maggiore o uguale a valuation_date.');
    elseif target_date == valuation_date
        DiscountFactor = 1.0;
        return;
    end

    % Filter observations available up to valuation_date (avoids look-ahead bias
    % and handles US holidays when SOFR is not quoted)
    valid_rows = sofr_rates(sofr_rates.date <= valuation_date & isfinite(sofr_rates.sofr_rate), :);
    if isempty(valid_rows)
        error('Nessun tasso SOFR disponibile fino alla data %s.', string(valuation_date));
    end

    % Select the most recent available rate
    [~, idx] = max(valid_rows.date);
    r = valid_rows.sofr_rate(idx);

    % Year fraction (ACT/365) converted from duration to double
    tau = days(target_date - valuation_date) / 365;

    DiscountFactor = exp(-r * tau);
end