function [active_positions, hedging_params, rebalanced, fallbackToDelta] = HedgeDeltaVegaMinCost( ...
    active_positions, hedging_params, model, market, dataset, Kput, Kcall, ...
    method, eu_method, dynamics, Nsim, seed)
% HEDGEDELTAVEGAMINCOST Computes minimum-cost Delta-Vega neutral hedge
% positions (in number of contracts) using two futures and four European options.
%
% The hedging instruments are:
%   1-2. Futures F1 and F2
%   3-6. Four European options (Call and Put on each future)
%
% The strategy minimizes bid-ask execution costs via linear programming
% while imposing Delta and Vega neutrality on both underlying futures,
% subject to a no-trade region and maximum option position bounds.
%
% Existing positions are maintained if the rebalancing interval has not
% elapsed or if portfolio Greeks remain within the no-trade tolerances.
%
% Inputs:
%   active_positions - Struct containing current contract positions:
%                        .futures (.F1.quantity, .F2.quantity)
%                        .options (4-row table with ticker, type, expiration, quantity)
%   hedging_params   - Struct of hedging configuration and state:
%                        .last_hedge, .hedge_time, .shiftVol, .shift_logic,
%                        .notional_collar, .notional_contract, .deltaTol, .vegaTol
%   model            - Calibrated model parameters struct
%   market           - Current market snapshot (futures & option bid/ask quotes)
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
%   active_positions - Updated target hedge contract positions
%   hedging_params   - Updated hedging state (.last_hedge updated on rebalance)
%   rebalanced       - True if rebalancing was completed, false otherwise
%   fallbackToDelta  - True if Delta-Vega optimization cannot be performed
%                      (e.g., missing quotes, rank-deficient Greeks, LP failure)
%                      and a DailyDelta fallback is required

    if nargin < 8 || isempty(method)
        method = "MomentMatching";
    end

    if nargin < 9 || isempty(eu_method)
        eu_method = method;
    end

    if nargin < 10 || isempty(dynamics)
        dynamics = "gbm";
    end

    if nargin < 11
        Nsim = [];
    end

    if nargin < 12 || isempty(seed)
        seed = 42;
    end

    todayDate       = market.ValuationDate;
    rebalanced      = false;
    fallbackToDelta = false;

    %% 1. Check Rebalancing Frequency

    if ~isnat(hedging_params.last_hedge) && ...
       days(todayDate - hedging_params.last_hedge) < hedging_params.hedge_time
        return;
    end

    %% 2. Validate Hedging Instruments

    if height(active_positions.options) ~= 4
        error('HedgeDeltaVegaMinCost:InvalidOptions', ...
            'Exactly four hedging options are required.');
    end

    % Initialize tradable option indices and underlying legs
    tradableIdx  = [];
    tradableLegs = [];

    % Initialize futures execution prices
    bid = [market.F1_bid; market.F2_bid];
    ask = [market.F1_ask; market.F2_ask];
    mid = (bid + ask) / 2;

    % Check futures quotes
    if any(~isfinite([bid; ask; mid])) || ...
       any(bid < 0) || any(ask < bid)

        warning('HedgeDeltaVegaMinCost:InvalidFuturesQuotes', ...
            'Invalid futures quotes on %s. Skipping hedging.', ...
            datestr(todayDate));

        rebalanced = false;
        return;
    end

    % Check each European hedging option
    for i = 1:4

        opt = active_positions.options(i, :);

        % Expired options cannot be traded
        if opt.expiration <= todayDate
            continue;
        end

        ticker = string(opt.option_ticker);
        otype  = string(opt.option_type);

        % Search the option in the first futures option chain
        idx1 = find( ...
            strcmpi(string(market.OptionsLeg1.option_ticker), ticker) & ...
            strcmpi(string(market.OptionsLeg1.option_type), otype));

        % Search the option in the second futures option chain
        idx2 = find( ...
            strcmpi(string(market.OptionsLeg2.option_ticker), ticker) & ...
            strcmpi(string(market.OptionsLeg2.option_type), otype));

        % Identify the underlying leg and retrieve the quote
        if numel(idx1) == 1 && isempty(idx2)

            quote = market.OptionsLeg1(idx1, :);
            leg   = 1;

        elseif numel(idx2) == 1 && isempty(idx1)

            quote = market.OptionsLeg2(idx2, :);
            leg   = 2;

        else

            % Exclude missing or ambiguously identified options
            warning('HedgeDeltaVegaMinCost:MissingOption', ...
                'Option %s (%s) unavailable on %s. Excluding from optimization.', ...
                char(ticker), char(otype), datestr(todayDate));

            continue;
        end

        optionBid = quote.option_bid;
        optionAsk = quote.option_ask;

        % Check whether the option has valid executable quotes
        isTradable = ...
            isfinite(optionBid) && ...
            isfinite(optionAsk) && ...
            optionBid >= 0 && ...
            optionAsk >= optionBid;

        if ~isTradable

            warning('HedgeDeltaVegaMinCost:InvalidQuote', ...
                'Invalid bid-ask quote for %s on %s. Excluding from optimization.', ...
                char(ticker), datestr(todayDate));

            continue;
        end

        % Store the tradable option and its underlying leg
        tradableIdx(end+1)  = i;
        tradableLegs(end+1) = leg;

        % Append execution prices only for tradable options
        bid(end+1, 1) = optionBid;
        ask(end+1, 1) = optionAsk;
        mid(end+1, 1) = (optionBid + optionAsk) / 2;

    end

    %% Check Minimum Hedging Instrument Availability

    % Require at least one tradable option on each future
    hasF1 = any(tradableLegs == 1);
    hasF2 = any(tradableLegs == 2);

    if ~hasF1 || ~hasF2

        warning('HedgeDeltaVegaMinCost:InsufficientOptions', ...
            'Insufficient tradable options on %s. Falling back to DailyDelta.', ...
            datestr(todayDate));

        rebalanced      = false;
        fallbackToDelta = true;
        return;
    end

    %% 3. Pre-Compute Shifted Models & Construct Hedging Sensitivity Matrix

    d_vol       = hedging_params.shiftVol;
    shift_logic = hedging_params.shift_logic;

    legModelsUp = cell(1, 2);
    legModelsDn = cell(1, 2);

    % Apply smile perturbation and recalibrate once per active underlying leg
    for leg = unique(tradableLegs)
        t_shift = tic;
        fprintf('  [Greeks] Building shifted models for Leg %d (%s)... ', leg, dynamics);
        [m_up, m_dn, isValidLeg] = buildShiftedLegModels( ...
            model, market, leg, d_vol, shift_logic, dynamics, dataset, Kput, Kcall);

        fprintf('done (%.3fs)\n', toc(t_shift));

        if ~isValidLeg
            warning('HedgeDeltaVegaMinCost:InvalidShiftedModel', ...
                'Unable to build shifted Vega models for Leg %d on %s. Falling back to DailyDelta.', ...
                leg, datestr(todayDate));
            fallbackToDelta = true;
            return;
        end

        legModelsUp{leg} = m_up;
        legModelsDn{leg} = m_dn;
    end

    %% 4. Compute Asian Collar Greeks

    t_greek = tic;
    fprintf('  [Greeks] Computing Asian Collar Delta (%s, %s)... ', method, dynamics);
    [DeltaCollar1, DeltaCollar2] = ComputeDelta_Asian( ...
        model, market, dataset, Kput, Kcall, ...
        method, dynamics, Nsim, seed);
    fprintf('done (%.3fs)\n', toc(t_greek));

    t_greek = tic;
    fprintf('  [Greeks] Computing Asian Collar Vega (%s, %s)... ', method, dynamics);
    [VegaCollar1, VegaCollar2, ~] = ComputeVega_Asian( ...
        legModelsUp{1}, legModelsDn{1}, legModelsUp{2}, legModelsDn{2}, ...
        market, dataset, Kput, Kcall, method, dynamics, Nsim, seed, d_vol);
    fprintf('done (%.3fs)\n', toc(t_greek));
    
    notional_ratio = hedging_params.notional_collar / hedging_params.notional_contract;
    greeks_collar = notional_ratio* [DeltaCollar1;
                                     DeltaCollar2;
                                     VegaCollar1;
                                     VegaCollar2];

    % Futures have unit Delta and zero Vega
    A = [1, 0;
         0, 1;
         0, 0;
         0, 0];

    for j = 1:numel(tradableIdx)

        i   = tradableIdx(j);
        leg = tradableLegs(j);
        opt = active_positions.options(i, :);

        fprintf('  [Greeks] EU Option %d/%d (%s): ', ...
            j, numel(tradableIdx), char(string(opt.option_ticker)));

        t_greek = tic;
        [Delta1, Delta2] = ComputeDelta_EU( ...
            opt, model, market, dataset, ...
            eu_method, dynamics, Nsim, seed);
        fprintf('Delta (%s) = %.3fs | ', eu_method, toc(t_greek));

        t_greek = tic;
        [Vega1, Vega2] = ComputeVega_EU( ...
            opt, model, legModelsUp{leg}, legModelsDn{leg}, market, dataset, ...
            eu_method, dynamics, Nsim, seed, d_vol);
        fprintf('Vega (%s) = %.3fs\n', eu_method, toc(t_greek));

        A(:, end+1) = [Delta1; Delta2; Vega1; Vega2];

    end

    %% 5. Extract Current Hedge Quantities

    q_old = [active_positions.futures.F1.quantity;
             active_positions.futures.F2.quantity;
             active_positions.options.quantity(tradableIdx)];

    n     = numel(q_old);
    q_old = q_old(:);

    %% 6. Validate Greeks and Positions

    if any(~isfinite(A(:))) || ...
       any(~isfinite(greeks_collar)) || ...
       any(~isfinite(q_old))

        warning('HedgeDeltaVegaMinCost:InvalidGreeks', ...
            'Invalid Greeks or positions on %s. Falling back to DailyDelta.', ...
            datestr(todayDate));
        fallbackToDelta = true;

        return;
    end

    if rank(A) < 4
        warning('HedgeDeltaVegaMinCost:RankDeficient', ...
            'Hedging matrix has insufficient rank on %s. Falling back to DailyDelta.', ...
            datestr(todayDate));
        fallbackToDelta = true;

        return;
    end

    %% 7. Check No-Trade Region

    deltaTol = hedging_params.deltaTol * notional_ratio;
    vegaTol = hedging_params.vegaTol * notional_ratio;

    % Current portfolio Greeks before rebalancing
    portfolioGreeks = -greeks_collar + A * q_old;

    if all(abs(portfolioGreeks(1:2)) < deltaTol) && ...
       all(abs(portfolioGreeks(3:4)) < vegaTol)

        rebalanced = false;
        warning('annaBelli')
        return;
    end

    %% 8. Build Minimum Transaction Cost Problem

    % Define positive buying and selling quantities:
    %
    % q_new = q_old + u - v
    %
    % u >= 0: quantities bought
    % v >= 0: quantities sold
    %
    % Neutrality constraint (short 1 collar defined as Call - Put):
    %
    % -greeks_collar + A * q_new = 0  ==>  A * q_new = greeks_collar
    %
    % Therefore:
    %
    % A * (u - v) = greeks_collar - A * q_old

    Aeq = [A, -A];

    beq = greeks_collar - A * q_old;

    % Unit transaction costs relative to the reference midpoint
    c_buy  = ask - mid;
    c_sell = mid - bid;

    % Minimize total execution costs
    f = [c_buy; c_sell];

    % Nonnegative buy and sell quantities
    lb = zeros(2*n, 1);

    %% 9. Solve Linear Programming Problem

    optionsLP = optimoptions('linprog', ...
        'Display', 'none');

    %% Maximum Option Position Constraints

    % Maximum absolute quantity held per European option
    Qmax = 5 * notional_ratio;
    
    % Build constraints only for tradable options
    nOptions = numel(tradableIdx);
    
    % Select option positions, excluding the two futures
    B = [zeros(nOptions, 2), eye(nOptions)];
    
    % Enforce -Qmax <= q_old + u - v <= Qmax
    Aineq = [ B, -B;
             -B,  B];
    
    bineq = [ Qmax * ones(nOptions, 1) - B * q_old;
              Qmax * ones(nOptions, 1) + B * q_old];

    [x, ~, exitflag] = linprog( ...
    f, Aineq, bineq, Aeq, beq, lb, [], optionsLP);

    % Keep current positions if optimization fails
    if exitflag <= 0 || isempty(x)

        warning('HedgeDeltaVegaMinCost:OptimizationFailed', ...
            'Optimization failed on %s. Skipping rebalancing.', ...
            datestr(todayDate));

        fallbackToDelta = true;
        rebalanced = false;

        return;
    end

    %% 10. Compute New Hedge Quantities

    % Net trades: purchases minus sales
    dq = x(1:n) - x(n+1:2*n);

    % Updated target quantities
    q_new = q_old + dq;

    %% 11. Verify Delta-Vega Neutrality

    residualGreeks = -greeks_collar + A * q_new;

    tolerance = 1e-5 * max(1, norm(greeks_collar, inf));

    if norm(residualGreeks, inf) > tolerance

        warning('HedgeDeltaVegaMinCost:ResidualExposure', ...
            'Hedge residual exceeds tolerance on %s.', ...
            datestr(todayDate));

        return;
    end

    %% 12. Update Hedging Positions

    active_positions.futures.F1.quantity = q_new(1);
    active_positions.futures.F2.quantity = q_new(2);

    active_positions.options.quantity(tradableIdx) = q_new(3:end);

    %% 13. Print Hedge Diagnostics

    fprintf('\n--- Minimum-Cost Delta-Vega Hedge: %s ---\n', ...
        datestr(todayDate));

    fprintf('Collar Delta: F1 = %.6f | F2 = %.6f\n', ...
        DeltaCollar1, DeltaCollar2);

    fprintf('Collar Vega:  F1 = %.6f | F2 = %.6f\n', ...
        VegaCollar1, VegaCollar2);

    fprintf('Target futures: F1 = %.6f | F2 = %.6f\n', ...
        q_new(1), q_new(2));

    for i = 1:4
        fprintf('Option %d (%s): %.6f\n', ...
            i, char(string(active_positions.options.option_ticker(i))), ...
            active_positions.options.quantity(i));
    end

    fprintf('Estimated transaction cost: %.6f\n', ...
        f.' * x);

    fprintf('Residual Delta: F1 = %.8f | F2 = %.8f\n', ...
        residualGreeks(1), residualGreeks(2));

    fprintf('Residual Vega:  F1 = %.8f | F2 = %.8f\n', ...
        residualGreeks(3), residualGreeks(4));

    %% 14. Update Rebalancing State

    hedging_params.last_hedge = todayDate;
    rebalanced = true;

end