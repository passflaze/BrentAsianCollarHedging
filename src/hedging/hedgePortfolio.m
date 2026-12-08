function [active_positions, net_balance, hedging_params, transactionCosts, interestPnL] = hedgePortfolio( ...
        active_positions, net_balance, model, market, dataset, Kcall, Kput, ...
        hedging_params, method, dynamics, Nsim, dailySeed, market_prev)
% HEDGEPORTFOLIO Dispatches the portfolio rebalancing logic according to the
% selected hedging strategy (with automatic DailyDelta fallback if needed),
% rounds target positions to whole contracts, logs rebalancing status, and
% updates the cash account (net_balance) via daily interest accrual and
% trade settlement.
%
% Inputs:
%   active_positions - Struct of current open contract positions (.options table, .futures struct)
%   net_balance      - Scalar cash account balance (in USD) prior to today's step
%   model            - Struct of calibrated market parameters (smiles, rho, Heston/Bates fields)
%   market           - Struct of today's market snapshot from getMarketData
%   dataset          - Struct containing fixing calendar and historical data
%   Kcall            - Fixed Call strike of the Asian collar (scalar)
%   Kput             - Calibrated Put strike of the Asian collar (scalar)
%   hedging_params   - Struct of strategy configuration and state (.methods, .greekmethod,
%                      .greekNsim, .last_hedge, .notional_contract, etc.)
%   method           - Asian collar pricing method string (e.g., "MomentMatching", "MonteCarlo")
%   dynamics         - Underlying dynamics string (e.g., "gbm", "heston", "batesmerton", "bateskou")
%   Nsim             - Number of Monte Carlo simulation paths (scalar)
%   dailySeed        - Random seed for reproducible daily Greek/price estimation
%   market_prev      - (Optional) Previous day's market snapshot (default: [] on first day)
%
% Outputs:
%   active_positions - Updated struct of integer target contract positions held into the next day
%   net_balance      - Updated scalar cash balance (in USD) after interest accrual and trade cash flows
%   hedging_params   - Updated strategy struct (e.g., updated .last_hedge timestamp)
%   transactionCosts - Struct with .options and .futures execution costs (in USD)
%   interestPnL      - Interest earned or paid on the cash balance (in USD)


    %% 1. Snapshot Pre-Rebalance Positions
    old_active_positions = active_positions;
    if nargin < 13
        market_prev = [];
    end

    eu_method = hedging_params.greekmethod;
    greekNsim = hedging_params.greekNsim;

    %% 2. Execute Selected Hedging Strategy
    switch hedging_params.methods
        case "DailyDelta"
            [active_positions, hedging_params, rebalanced] = HedgeDailyDelta( ...
                active_positions, hedging_params, model, market, dataset, ...
                Kput, Kcall, method, eu_method, dynamics, greekNsim, dailySeed);

        case "DeltaVega"
            [active_positions, hedging_params, rebalanced] = HedgeDeltaVega( ...
                active_positions, hedging_params, model, market, dataset, Kput, Kcall, ...
                method, eu_method, dynamics, greekNsim, dailySeed);
            
        case "DeltaVegaMinCost"
            [active_positions, hedging_params, rebalanced, fallbackToDelta] = HedgeDeltaVegaMinCost( ...
                active_positions, hedging_params, model, market, dataset, Kput, Kcall, ...
                method, eu_method, dynamics, greekNsim, dailySeed);

            if fallbackToDelta
                fprintf('[%s] Entering DailyDelta fallback...\n', string(market.ValuationDate));
                [active_positions, hedging_params, rebalanced] = HedgeDailyDelta( ...
                    active_positions, hedging_params, model, market, dataset, ...
                    Kput, Kcall, method, eu_method, dynamics, greekNsim, dailySeed);
            end
         case "DeltaVegaATM"

            [active_positions, hedging_params, rebalanced, fallbackToDelta] = ...
                HedgeDeltaVegaATM( ...
                    active_positions, hedging_params, model, market, dataset, ...
                    Kput, Kcall, method, dynamics, Nsim, dailySeed);
        
            if fallbackToDelta
        
                fprintf('[%s] Entering DailyDelta fallback...\n', ...
                    string(market.ValuationDate));
        
                [active_positions, hedging_params, rebalanced] = HedgeDailyDelta( ...
                    active_positions, hedging_params, model, market, dataset, ...
                    Kput, Kcall, method, dynamics, Nsim, dailySeed);
            end
    end

    %% Round Hedge Positions to Whole Contracts

    active_positions.futures.F1.quantity = ...
        round(active_positions.futures.F1.quantity);
    
    active_positions.futures.F2.quantity = ...
        round(active_positions.futures.F2.quantity);
    
    active_positions.options.quantity = ...
        round(active_positions.options.quantity);

    %% 3. Log Rebalancing Status
    fprintf('[%s] Rebalanced: %s\n', string(market.ValuationDate), string(rebalanced));

    %% 4. Accrue Cash Interest and Settle Rebalancing Cash Flows
    % Runs daily even when rebalanced == false so SOFR interest accrues on net_balance
    [net_balance, transactionCosts, interestPnL] = UpdateNetBalance(net_balance,...
        market.SofrRate, old_active_positions, active_positions, market, market_prev, hedging_params.notional_contract);

end