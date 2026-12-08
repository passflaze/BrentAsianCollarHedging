function model = calibrateMarket(market, dataset, params_corr, Kcall, Kput, dynamics, prev_model, lambda_bates)
% CALIBRATEMARKET Calibrates market parameters (EWMA correlation, implied
% volatility smiles, and decoupled single-leg model parameters) and
% maps collar strikes to single-name volatilities.
%
% Inputs:
%   market       - Struct containing current valuation date, futures prices,
%                  options tables, and futures history
%   dataset      - Struct containing fixing calendar and reference data
%   params_corr  - Struct of EWMA correlation parameters (rho0, lambda, minObs, maxObs)
%   Kcall        - Basket strike for the Call leg (scalar)
%   Kput         - Basket strike for the Put leg (scalar, or NaN/empty if not yet solved)
%   dynamics     - Futures dynamics: "gbm" (default), "heston", "batesmerton", or "bateskou"
%   prev_model   - (optional) Previous day's calibrated model struct for fallback/warm-start
%   lambda_bates - (optional) Fixed jump intensity for Bates calibration
%
% Output:
%   model        - Calibrated model struct with macro-structure:
%                    Common fields (all dynamics):
%                      .rho               - Estimated EWMA correlation between leg 1 and leg 2
%                      .smile_leg1/2      - Implied volatility smile structs for each leg
%                      .K_eqCall, .sigma_impliedCall, .KeffCall - Call smile mappings
%                      .K_eqPut,  .sigma_impliedPut,  .KeffPut  - Put smile mappings (or NaNs)
%                    Model-specific sub-structs:
%                      .heston            - (if "heston" or "bates*") 1x2 single-leg diffusive parameters
%                      .bates             - (if "bates*") 1x2 jump-diffusion parameters and nested jump struct
    
    if nargin < 6 || isempty(dynamics)
        dynamics = "gbm";
    end

    if nargin < 7
        prev_model = [];
    end

    if nargin >= 8 && ~isempty(lambda_bates)
        model.bates.lambda = lambda_bates;
    end

    % 1. Estimate correlation between the two futures legs
    model.rho = estimateCorrelation(market.FuturesHistory, params_corr);

    % 2. Extract OTM implied volatility smiles for both legs
    [model.smile_leg1, model.smile_leg2] = impliedVolatility(market.ValuationDate, market, false);

    % 2b. Fallback to previous smiles if option quotes are missing/expired
    if isempty(model.smile_leg1) || isempty(model.smile_leg1.IV) || all(isnan(model.smile_leg1.IV))
        if ~isempty(prev_model) && ~isempty(prev_model.smile_leg1.IV)
            model.smile_leg1 = prev_model.smile_leg1;
            fprintf('[%s] Fallback triggered: using previous smile for Leg 1.\n', ...
                string(market.ValuationDate));
        else
            error('calibrateMarket:MissingSmile1', ...
                'No valid smile available for Leg 1 on %s.', string(market.ValuationDate));
        end
    end

    if isempty(model.smile_leg2) || isempty(model.smile_leg2.IV) || all(isnan(model.smile_leg2.IV))
        if ~isempty(prev_model) && ~isempty(prev_model.smile_leg2.IV)
            model.smile_leg2 = prev_model.smile_leg2;
            fprintf('[%s] Fallback triggered: using previous smile for Leg 2.\n', ...
                string(market.ValuationDate));
        else
            error('calibrateMarket:MissingSmile2', ...
                'No valid smile available for Leg 2 on %s.', string(market.ValuationDate));
        end
    end

    % 3. Map Call strike onto the smiles
    [model.K_eqCall, model.sigma_impliedCall, model.KeffCall] = ...
        fitSmile(model.smile_leg1, model.smile_leg2, market, dataset, Kcall);

    % 3b. Calibrate decoupled single-leg Heston models if required
    switch lower(string(dynamics))
        case "gbm"

        case "heston"
            fields = {'x0', 'sigma0', 'k', 'theta', 'eta', 'rho', 'ttm', 'calib_rmse', 'exitflag'};
            for leg = 1:2
                try
                    h = calibrateHeston(market.ValuationDate, market, model, leg, prev_model, false);
                    for f = 1:numel(fields)
                        model.heston.(fields{f})(1, leg) = h.(fields{f});
                    end
                catch ME
                    if ~isempty(prev_model) && isfield(prev_model, 'heston')
                        for f = 1:numel(fields)
                            fn = fields{f};
                            model.heston.(fn)(1, leg) = prev_model.heston.(fn)(min(leg, end));
                        end
                        fprintf('[%s] Fallback triggered: using previous Heston parameters for Leg %d (%s).\n', ...
                            string(market.ValuationDate), leg, ME.message);
                    else
                        rethrow(ME);
                    end
                end
            end

            case {"batesmerton", "bateskou"}
            jump_model = erase(lower(string(dynamics)), "bates");
            model.bates.jump_model = jump_model;
            for leg = 1:2
                try
                    [b, h] = calibrateBates(market.ValuationDate, market, model, leg, jump_model, prev_model, false);
                    for fn = fieldnames(h)', model.heston.(fn{1})(1, leg) = h.(fn{1}); end
                    for fn = {'ttm', 'lambda', 'calib_rmse', 'exitflag'}, model.bates.(fn{1})(1, leg) = b.(fn{1}); end
                    for fn = fieldnames(b.(jump_model))', model.bates.(jump_model).(fn{1})(1, leg) = b.(jump_model).(fn{1}); end
                catch ME
                    if ~isempty(prev_model) && isfield(prev_model, 'heston') && isfield(prev_model, 'bates') && isfield(prev_model.bates, jump_model)
                        for fn = fieldnames(prev_model.heston)', model.heston.(fn{1})(1, leg) = prev_model.heston.(fn{1})(min(leg, end)); end
                        for fn = {'ttm', 'lambda', 'calib_rmse', 'exitflag'}, model.bates.(fn{1})(1, leg) = prev_model.bates.(fn{1})(min(leg, end)); end
                        for fn = fieldnames(prev_model.bates.(jump_model))', model.bates.(jump_model).(fn{1})(1, leg) = prev_model.bates.(jump_model).(fn{1})(min(leg, end)); end
                        fprintf('[%s] Fallback triggered: using previous Bates (%s) parameters for Leg %d (%s).\n', ...
                            string(market.ValuationDate), upper(jump_model), leg, ME.message);
                    else
                        rethrow(ME);
                    end
                end
            end

        otherwise
            error('calibrateMarket:Invaliddynamics', ...
                'Unknown calibration dynamics "%s". Expected "gbm" or "heston".', string(dynamics));
    end

    % 4. Map Put strike onto the smiles (skip if Kput is not yet defined, e.g., Day 1)
    if nargin < 5 || isempty(Kput) || isnan(Kput)
        model.K_eqPut          = [NaN, NaN];
        model.sigma_impliedPut = [NaN, NaN];
        model.KeffPut          = NaN;
    else
        [model.K_eqPut, model.sigma_impliedPut, model.KeffPut] = ...
            fitSmile(model.smile_leg1, model.smile_leg2, market, dataset, Kput);
    end
end