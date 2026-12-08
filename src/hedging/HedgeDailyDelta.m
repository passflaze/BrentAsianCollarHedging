function [active_positions, hedging_params, rebalanced] = HedgeDailyDelta( ...
    active_positions, hedging_params, model, market, dataset, Kput, Kcall, method, eu_method, dynamics, Nsim, seed)
% HEDGEDAILYDELTA Computes target futures contract quantities to neutralize
% the total Delta exposure of the portfolio (short Asian collar + any open
% European options), subject to a rebalancing frequency constraint and a
% Delta no-trade region. Existing option positions are left unchanged.
%
% Inputs:
%   active_positions - Struct containing current contract positions:
%                        .futures (.F1.quantity, .F2.quantity)
%                        .options (table with ticker, type, quantity)
%   hedging_params   - Struct of hedging configuration and state:
%                        .last_hedge, .hedge_time, .notional_collar,
%                        .notional_contract, .deltaTol
%   model            - Calibrated model parameters struct
%   market           - Current market snapshot
%   dataset          - Market data and fixing calendar
%   Kput             - Asian collar put strike
%   Kcall            - Asian collar call strike
%   method           - (Optional) Asian Collar pricing method: "MomentMatching"
%                      (default) or "MonteCarlo"
%   eu_method        - (Optional) European options pricing method: "analytic",
%                      "fft", "MomentMatching", or "MonteCarlo" (default: method)
%   dynamics         - (Optional) Underlying dynamics: "gbm" (default), "heston",
%                      "batesmerton", or "bateskou"
%   Nsim             - (Optional) Monte Carlo simulation paths (default: [])
%   seed             - (Optional) Random seed for Monte Carlo (default: 42)
%
% Outputs:
%   active_positions - Updated target futures contract positions
%   hedging_params   - Updated hedging state (.last_hedge updated on rebalance)
%   rebalanced       - True if rebalancing was completed, false otherwise

    if nargin < 8  || isempty(method),    method    = "MomentMatching"; end
    if nargin < 9  || isempty(eu_method), eu_method = method;           end
    if nargin < 10 || isempty(dynamics),  dynamics  = "gbm";            end
    if nargin < 11,                       Nsim      = [];               end
    if nargin < 12 || isempty(seed),      seed      = 42;               end

    todayDate  = market.ValuationDate;
    rebalanced = false;

    %% 1. Check Rebalancing Frequency
    if ~isnat(hedging_params.last_hedge) && ...
       days(todayDate - hedging_params.last_hedge) < hedging_params.hedge_time
        return;
    end

    %% 2. Compute Asian Collar Partial Deltas (Call - Put)
    notional_ratio = hedging_params.notional_collar / hedging_params.notional_contract;

    [DeltaCollar1, DeltaCollar2] = ComputeDelta_Asian( ...
        model, market, dataset, Kput, Kcall, method, dynamics, Nsim, seed);
    DeltaCollar1 = notional_ratio * DeltaCollar1;
    DeltaCollar2 = notional_ratio * DeltaCollar2;

    %% 3. Compute Partial Deltas of Existing European Options in Portfolio
    DeltaOpt1 = 0;
    DeltaOpt2 = 0;

    if isfield(active_positions, 'options') && ~isempty(active_positions.options)
  
        for i = 1:height(active_positions.options)
            q_opt = active_positions.options.quantity(i);
            if q_opt == 0
                continue;
            end

            opt = active_positions.options(i, :);
            try
                [d1, d2] = ComputeDelta_EU( ...
                    opt, model, market, dataset, eu_method, dynamics, Nsim, seed);
                if isfinite(d1) && isfinite(d2)
                    DeltaOpt1 = DeltaOpt1 + q_opt * d1;
                    DeltaOpt2 = DeltaOpt2 + q_opt * d2;
                end
            catch
                % Option expired or delisted from chain: its residual Delta exposure is 0
                warning('HedgeDailyDelta:OptionUnavailable', ...
                    'Option %s unavailable on %s. Treating residual Delta as 0.', ...
                    char(string(opt.option_ticker)), datestr(todayDate));
            end
        end
    end

    %% 4. Check No-Trade Region

    deltaTol = hedging_params.deltaTol * notional_ratio;
    
    % Current total portfolio Delta exposures
    portfolioDelta1 = -DeltaCollar1 + DeltaOpt1 + ...
        active_positions.futures.F1.quantity;
    
    portfolioDelta2 = -DeltaCollar2 + DeltaOpt2 + ...
        active_positions.futures.F2.quantity;
    
    % Skip rebalancing if both Delta exposures are within tolerance
    if abs(portfolioDelta1) < deltaTol && ...
       abs(portfolioDelta2) < deltaTol
    
        fprintf('[%s] Portfolio Delta within tolerance. Skipping hedge.\n', ...
            datestr(todayDate));
    
        rebalanced = false;
        return;
    end

    %% 5. Compute Target Futures Positions (Short 1 Collar: -DeltaCollar + DeltaOpt + target_F = 0)
    target_F1 = DeltaCollar1 - DeltaOpt1;
    target_F2 = DeltaCollar2 - DeltaOpt2;

    if ~isfinite(target_F1) || ~isfinite(target_F2)
        warning('HedgeDailyDelta:InvalidDelta', ...
            'Non-finite target Delta on %s. Skipping rebalancing.', datestr(todayDate));
        return;
    end

    active_positions.futures.F1.quantity = target_F1;
    active_positions.futures.F2.quantity = target_F2;

    %% 6. Update Rebalancing State
    hedging_params.last_hedge = todayDate;
    rebalanced = true;

    %% 7. Print Hedge Diagnostics

    fprintf('\n--- Daily Delta Hedge: %s ---\n', ...
        datestr(todayDate));

    fprintf('Collar Delta:  F1 = %.6f | F2 = %.6f\n', ...
        DeltaCollar1, DeltaCollar2);

    fprintf('Options Delta: F1 = %.6f | F2 = %.6f\n', ...
        DeltaOpt1, DeltaOpt2);

    fprintf('Target futures: F1 = %.6f | F2 = %.6f\n', ...
        target_F1, target_F2);

    residualDelta1 = -DeltaCollar1 + DeltaOpt1 + target_F1;
    residualDelta2 = -DeltaCollar2 + DeltaOpt2 + target_F2;

    fprintf('Residual Delta: F1 = %.8f | F2 = %.8f\n', ...
        residualDelta1, residualDelta2);
end