function [Delta1, Delta2] = ComputeDelta_Asian(model, market, dataset, Kput, Kcall, method, dynamics, Nsim, seed)
% COMPUTEDELTA Computes the two partial Deltas (Delta1 w.r.t. F1, Delta2 w.r.t. F2)
% for the Market Maker's portfolio: +1 Put(Kput) - 1 Call(Kcall).
%
% Inputs:
%   model    - Struct containing calibrated model parameters (e.g., rho, implied volatilities)
%   market   - Struct containing current market data (e.g., F1, F2, ValuationDate, etc.)
%   dataset  - Struct containing market tables and fixing calendar
%   Kput     - Strike price of the long Put option (scalar)
%   Kcall    - Strike price of the short Call option (scalar)
%   method   - Pricing method: "MonteCarlo" or "MomentMatching" (default: "MomentMatching")
%   dynamics - Futures dynamics: "GBM" or "Heston" (default: "GBM")
%   Nsim     - Number of Monte Carlo simulation paths (required if method == "MonteCarlo")
%   seed     - Fixed random seed for Common Random Numbers (default: 42)
%
% Outputs:
%   Delta1   - Partial derivative of the collar value w.r.t. F1 (holding F2 fixed)
%   Delta2   - Partial derivative of the collar value w.r.t. F2 (holding F1 fixed)

    if nargin < 6 || isempty(method)
        method = "MomentMatching";
    end
    if nargin < 7 || isempty(dynamics)
        dynamics = "GBM";
    end
    if nargin < 8
        Nsim = [];
    end
    if nargin < 9 || isempty(seed)
        seed = 42; % Fixed seed for Common Random Numbers
    end

    % Extract current futures prices
    F1 = market.F1;
    F2 = market.F2;

    % Relative bump size (0.5% of futures level)
    eps1 = 0.005 * F1; %(F1 + 1)?
    eps2 = 0.005 * F2; %(F1 + 1)?

    % Helper handle to price the Market Maker's collar (+Put -Call) for a given market struct
    evalCollar = @(mkt) priceAsianOption(model, mkt, dataset, Kcall,  "Call",  method, dynamics,Nsim, seed) - ...
                        priceAsianOption(model, mkt, dataset, Kput, "Put", method, dynamics, Nsim, seed);

    % --- 1. COMPUTE DELTA 1 (bump F1 only, keep F2 fixed) ---
    market_up1    = market;
    market_up1.F1 = F1 + eps1;

    market_dn1    = market;
    market_dn1.F1 = F1 - eps1;

    V_up1  = evalCollar(market_up1);
    V_dn1  = evalCollar(market_dn1);
    Delta1 = (V_up1 - V_dn1) / (2 * eps1);

    % --- 2. COMPUTE DELTA 2 (bump F2 only, keep F1 fixed) ---
    market_up2    = market;
    market_up2.F2 = F2 + eps2;

    market_dn2    = market;
    market_dn2.F2 = F2 - eps2;

    V_up2  = evalCollar(market_up2);
    V_dn2  = evalCollar(market_dn2);
    Delta2 = (V_up2 - V_dn2) / (2 * eps2);
end