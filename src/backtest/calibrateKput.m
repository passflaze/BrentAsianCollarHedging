function Kput = calibrateKput(market, dataset, params_corr, Kcall, method, dynamics, Nsim, x0, seed, lambda_bates)
% CALIBRATEKPUT Finds the Put strike (Kput) on Day 1 that makes the Asian
% Collar zero-cost (Call(Kcall) - Put(Kput) = 0).
% When method is Monte Carlo, a fixed RNG seed is passed across the Call
% and all candidate Put evaluations (Common Random Numbers) so the objective
% function is smooth and monotonic for fzero.
%
% Inputs:
%   market       - Struct of Day 1 market data from getMarketData
%   dataset      - Struct containing fixing calendar and reference data
%   params_corr  - Struct of EWMA correlation parameters
%   Kcall        - Fixed Call strike of the collar (scalar)
%   method       - Pricing method string (e.g., "montecarlo", "momentmatching")
%   dynamics     - Underlying dynamics string (e.g., "gbm", "heston", "bates")
%   Nsim         - Number of Monte Carlo simulations (scalar)
%   x0           - (Optional) Initial guess for Kput (default: market.F1)
%   seed         - (Optional) RNG seed for Monte Carlo Common Random Numbers (default: [])
%   lambda_bates - (Optional) Fixed jump intensity for Bates dynamics (default: [])
%
% Output:
%   Kput         - Calibrated Put strike yielding a zero-cost collar

    if nargin < 8 || isempty(x0)
        x0 = market.F1;
    end

    if nargin < 9
        seed = [];
    end

    if nargin < 10
        lambda_bates = [];
    end

    modelInit = calibrateMarket(market, dataset, params_corr, Kcall, NaN, dynamics, lambda_bates);
    callDay1  = priceAsianOption(modelInit, market, dataset, Kcall, 'Call', method, dynamics, Nsim, seed);

    % 2. Solve Call(Kcall) - Put(k) = 0 using fzero
    opts = optimset('TolX', 1e-4, 'Display', 'off');
    Kput = fzero(@objectiveFun, x0, opts);

    %% Nested Objective Function
    function diff = objectiveFun(k)
        % Guard against non-positive strikes during fzero bracketing
        if k <= 0
            diff = callDay1 + abs(k) * 10;
            return;
        end

        % Map candidate Put strike k onto the implied volatility smiles
        model_k = modelInit;

        % Re-extract implied volatility only under GBM; Heston/Bates use full smile parameters
        if strcmpi(dynamics, 'gbm')
            [model_k.K_eqPut, model_k.sigma_impliedPut, model_k.KeffPut] = ...
                fitSmile(model_k.smile_leg1, model_k.smile_leg2, market, dataset, k);
        end

        putPrice = priceAsianOption(model_k, market, dataset, k, 'Put', method, dynamics, Nsim, seed);

        diff = callDay1 - putPrice;
    end
end