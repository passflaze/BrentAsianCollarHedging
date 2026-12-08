function [K_eq, sigma_implied, Keff] = fitSmile(smile_leg1, smile_leg2, market, dataset, K)
% FITSMILE Maps the basket strike K to equivalent single-name strikes (K1, K2)
% using sticky-moneyness on the remaining stochastic basket, and evaluates
% implied volatilities via PCHIP interpolation with flat extrapolation.
%
% Inputs:
%   smile_leg1    - Struct with sorted fields .K and .IV for leg 1
%   smile_leg2    - Struct with sorted fields .K and .IV for leg 2
%   market        - Struct from getMarketData (fields: F1, F2, nRealized, realizedFixings)
%   dataset       - Struct containing .fixingCalendar (table with fixingDate, legIndex)
%   K             - Basket option strike (scalar)
%
% Outputs:
%   K_eq          - 1x2 vector [K1, K2] of mapped single-name strikes
%   sigma_implied - 1x2 vector [sigma1, sigma2] of implied volatilities
%   Keff          - Effective strike on the remaining stochastic average

    nRealized = market.nRealized;
    A_real    = market.realizedFixings;
    N_total   = height(dataset.fixingCalendar);
    nRem      = N_total - nRealized;

    % Edge case: no remaining fixings (at or past maturity)
    if nRem <= 0
        K_eq          = [NaN, NaN];
        sigma_implied = [NaN, NaN];
        Keff          = NaN;
        return;
    end

    F1 = market.F1;
    F2 = market.F2;

    % 1. Effective strike on the remaining stochastic part
    Keff = (N_total * K - nRealized * A_real) / nRem;

    % 2. Remaining weights for each leg (uses only future fixing dates)
    remCalendar = dataset.fixingCalendar(nRealized + 1:end, :);
    n1_rem = sum(remCalendar.legIndex == 1);
    n2_rem = sum(remCalendar.legIndex == 2);

    w1 = n1_rem / nRem;
    w2 = n2_rem / nRem;

    % 3. Forward of the remaining basket and sticky-moneyness strike mapping
    F_rem     = w1 * F1 + w2 * F2;
    moneyness = Keff / F_rem;

    K1 = F1 * moneyness;
    K2 = F2 * moneyness;
    K_eq = [K1, K2];

    % 4. Evaluate smiles using PCHIP with flat extrapolation on the wings
    sigma1 = evalSmileFlat(smile_leg1, K1, n1_rem);
    sigma2 = evalSmileFlat(smile_leg2, K2, n2_rem);

    sigma_implied = [sigma1, sigma2];
end

%% Local Helper Function
function sigma = evalSmileFlat(smile, K_target, nLegRem)
% EVALSMILEFLAT Evaluates a smile via PCHIP with flat wing extrapolation.
% Returns NaN if the leg has no remaining fixings or an empty smile.

    if nLegRem == 0 || isempty(smile.K) || ~isfinite(K_target)
        sigma = NaN;
        return;
    end

    if isscalar(smile.K)
        sigma = smile.IV(1);
        return;
    end

    % Clamp target strike to [min(K), max(K)] to enforce flat extrapolation
    if K_target < smile.K(1)
        % Left wing: flat extrapolation (or replace with another method)
        sigma = smile.IV(1);
    elseif K_target > smile.K(end)
        % Right wing: flat extrapolation (or replace with another method)
        sigma = smile.IV(end);
    else
        % Interior: PCHIP interpolation
        sigma = pchip(smile.K, smile.IV, K_target);
    end
end