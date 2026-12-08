
function [active_positions, hedging_params, rebalanced] = HedgeDeltaVega( ...
    active_positions, hedging_params, model, market, dataset, Kput, Kcall, ...
    method,eu_method, dynamics, Nsim, seed)
% HEDGEDELTAVEGA Computes target futures and option positions to neutralize
% the Market Maker's Delta and Vega exposures on both underlying futures.
% The hedging portfolio consists of F1, F2, and two European options,
% one written on each futures contract.
% Rebalancing follows the frequency specified in hedging_params.hedge_time.
%
% Inputs:
%   active_positions - Struct containing current futures and option positions
%                      (.futures.F1.quantity, .futures.F2.quantity, .options)
%   hedging_params   - Struct with fields .last_hedge and .hedge_time
%   model            - Struct containing calibrated model parameters
%   market           - Struct containing current market data
%   dataset          - Struct containing market tables and fixing calendar
%   Kput             - Strike price of the long Asian Put
%   Kcall            - Strike price of the short Asian Call
%   method           - Pricing method: "MonteCarlo" or "MomentMatching"
%   dynamics         - Futures dynamics: "GBM" or "Heston"
%   Nsim             - Number of Monte Carlo simulations
%   seed             - Random seed for reproducibility
%
% Outputs:
%   active_positions - Updated struct containing target futures and option
%                      quantities required for Delta-Vega neutrality
%   hedging_params   - Updated struct with the new .last_hedge date
%   rebalanced       - Logical flag indicating whether rebalancing occurred

    if nargin < 8  || isempty(method),   method   = "momentmatching"; end
    if nargin < 9  || isempty(dynamics), dynamics = "gbm"; end
    if nargin < 10,                      Nsim     = []; end
    if nargin < 11 || isempty(seed),     seed     = 42; end

    todayDate = market.ValuationDate;
    rebalanced = false;

    % Check whether the required time has elapsed since the last hedge
    if isnat(hedging_params.last_hedge) || ...
       days(todayDate - hedging_params.last_hedge) >= hedging_params.hedge_time

        % Compute Market Maker collar Greeks (+Put -Call)
        [DeltaCollar1, DeltaCollar2] = ComputeDelta_Asian( ...
            model, market, dataset, Kput, Kcall, method, dynamics, Nsim, seed);

        [VegaCollar1, VegaCollar2, ~] = ComputeVega_Asian( ...
            model, market, dataset, Kput, Kcall, method, dynamics, Nsim, seed);

        % Require one European option on each underlying futures contract
        if height(active_positions.options) ~= 2
            error('HedgeDeltaVega:InvalidOptions', ...
                'Exactly two hedging options are required.');
        end  

        % Check availability of all hedging options in today's market
        options_market = [market.OptionsLeg1; market.OptionsLeg2];
        
        for i = 1:height(active_positions.options)
        
            opt = active_positions.options(i, :);
        
            mask = ...
                string(options_market.option_ticker) == string(opt.option_ticker) & ...
                string(options_market.option_type) == string(opt.option_type);
        
            if ~any(mask)
        
                warning('HedgeDeltaVega:MissingOption', ...
                    'Option %s not available on %s. Skipping rebalancing.', ...
                    string(opt.option_ticker), string(todayDate));
        
                rebalanced = false;
                return;
            end
        end

        % Construct the sensitivity matrix for futures and hedging options
        A = [1, 0;
             0, 1;
             0, 0;
             0, 0];

        % Compute and aggregate unit Greeks by underlying futures contract
        for i = 1:height(active_positions.options)

            opt = active_positions.options(i, :);

            [Delta1, Delta2] = ComputeDelta_EU( ...
                opt, model, market, dataset, eu_method, dynamics, Nsim, seed);

            [Vega1, Vega2] = ComputeVega_EU( ...
                opt, model, market, dataset, eu_method, dynamics, Nsim, seed);
            % Print European option Greeks
            fprintf('Option: %s (%s)\n', ...
                string(opt.option_ticker), string(opt.option_type));
            
            fprintf('  Delta F1: %.6f | Delta F2: %.6f\n', Delta1, Delta2);
            fprintf('  Vega  F1: %.6f | Vega  F2: %.6f\n', Vega1, Vega2);

            A(:, end+1) = [Delta1; Delta2; Vega1; Vega2];
        end


        % Collar exposure vector
        greeks_collar = [DeltaCollar1;
                         DeltaCollar2;
                         VegaCollar1;
                         VegaCollar2];

        % Check that the hedging system is numerically well-conditioned
        if any(~isfinite(A(:))) || ...
           any(~isfinite(greeks_collar)) || ...
           rcond(A) < 1e-10
            error('HedgeDeltaVega:InvalidSystem', ...
                'Hedging matrix is singular or ill-conditioned.');
        end

        % Solve A*q = -greeks_collar for target hedging positions
        new_position = A \ greeks_collar;

        % Update target futures and option quantities
        active_positions.futures.F1.quantity = new_position(1);
        active_positions.futures.F2.quantity = new_position(2);

        active_positions.options.quantity = new_position(3:4);

        % Update last hedge date and rebalancing flag
        hedging_params.last_hedge = todayDate;
        rebalanced = true;
    end
end
