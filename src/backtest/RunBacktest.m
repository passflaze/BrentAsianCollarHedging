%% ========================================================================
%  ASIAN COLLAR DYNAMIC HEDGING BACKTEST
%  Simulates daily mark-to-market valuation, calibration, and Delta-Vega
%  hedging for a short Asian Collar position over the backtest horizon.
%  ========================================================================

%% 1. Environment Setup and Data Loading
clc; clear; close all;
addpath(genpath('src')); % Add all source subdirectories to the MATLAB path

fprintf('=== Starting Asian Collar Backtest ===\n');
fprintf('[Setup] Loading market dataset and backtest configuration...\n');

load(fullfile("data", "clean", "dataset_train.mat"), "dataset");
load(fullfile("data", "clean", "config.mat"), "config");

%% 2. Model, Hedging, and Pricing Configuration

% EWMA correlation estimator parameters between the two underlying futures (F1, F2)
params_corr.rho0   = 0.99;
params_corr.lambda = 0.70;
params_corr.minObs = 20;
params_corr.maxObs = 60;

% Hedging strategy configuration and state tracking
hedging_params             = struct();
hedging_params.last_hedge  = NaT;
hedging_params.hedge_time  = 2;                 % Rebalancing frequency (in calendar days)
hedging_params.methods     = "DeltaVegaMinCost";
hedging_params.greekmethod = "analytic"; % [analytic, fft, montecarlo]
hedging_params.greekNsim   = 1e4;
hedging_params.notional_collar = 1e6;
hedging_params.notional_contract = 1e3;
hedging_params.deltaTol = 0.01;
hedging_params.vegaTol = 0.2;
hedging_params.shiftVol = 0.01;
hedging_params.shift_logic = "parallel"; % [parallel, rotation]

% Pricing engine and stochastic dynamics settings
dynamics = "gbm"; % [gbm, heston, batesmerton]
method   = "momentmatching"; % [momentmatching(gbm), montecarlo]
Nsim     = 1e5;
lambda_bates = []; % change only if using bates 

% Asian Collar strike specification:
% Kcall is fixed by contract; Kput is solved on Day 1 for a zero-cost collar
Kcall = 78;
Kput  = NaN;

fprintf('[Config] Dynamics: %s | Pricing Method: %s | Nsim: %d | Strategy: %s (every %d days)\n', ...
    upper(dynamics), upper(method), Nsim, hedging_params.methods, hedging_params.hedge_time);

%% 3. Backtest Timeline and Pre-Allocation

% Use the union of F1 and F2 trading dates to capture the entire fixing window
% even if the front-month contract (F1) expires before the second leg (F2)

allDates = union(dataset.futures.F1.date, dataset.futures.F2.date);

% Identify the Asian collar maturity
collarExpiry = max(dataset.fixingCalendar.fixingDate);

% Build the valuation calendar
valuationDates = allDates( ...
    allDates >= config.startDate & allDates <= config.endDate);

% Find the first valuation date on or after collar maturity
idxFinal = find(valuationDates >= collarExpiry, 1, 'first');

if isempty(idxFinal)
    error('No valuation date available at or after collar maturity.');
end

% Stop the backtest at the collar liquidation date
valuationDates = valuationDates(1:idxFinal);

nDates = numel(valuationDates);

fprintf('[Timeline] Backtest window: %s to %s (%d trading days)\n', ...
    datestr(valuationDates(1)), datestr(valuationDates(end)), nDates);

% Pre-allocate results table for performance and memory efficiency
results = table( ...
    valuationDates(:), ...
    NaN(nDates, 1), NaN(nDates, 1), NaN(nDates, 1), ...
    NaN(nDates, 1), NaN(nDates, 1), ...
    NaN(nDates, 1), NaN(nDates, 1), cell(nDates, 1), ...
    'VariableNames', {'date', 'callPrice', 'putPrice', 'collarPrice', ...
                      'dailyPnL', 'netBalance', 'F1_qty', 'F2_qty', 'options'});

results.dailyPnL_net     = NaN(nDates, 1);
results.transactionCosts = NaN(nDates, 1);
results.interestPnL      = NaN(nDates, 1);

% Initialize portfolio holdings (flat prior to Day 1 execution)
active_positions.futures.F1.quantity = 0;
active_positions.futures.F2.quantity = 0;

% Initialize the four European hedging instruments (Call and Put on each future leg)
active_positions.options = table( ...
    ["COJ1C 75.00 Comdty"; ...
     "COJ1P 45.00 Comdty"; ...
     "COK1C 75.00 Comdty"; ...
     "COK1P 45.00 Comdty"], ...
    ["Call"; "Put"; "Call"; "Put"], ...
    zeros(4, 1), ...
    'VariableNames', {'option_ticker', 'option_type', 'quantity'});

% Store option expiration dates once at initialization
for j = 1:height(active_positions.options)

    ticker = active_positions.options.option_ticker(j);

    idx = find(dataset.options.option_ticker == ticker, 1);

    if isempty(idx)
        error('Option not found: %s', ticker);
    end

    active_positions.options.expiration(j) = ...
        dataset.options.expiration(idx);

end

net_balance = 0; % Cash account tracking cumulative trade cash flows and SOFR interest

%% 4. Initial Calibration and Zero-Cost Put Strike (Kput)

baseSeed = 0;
day      = results.date(1);

fprintf('\n[Day 1 Calibration] Retrieving initial market snapshot (%s) and solving for Kput...\n', ...
    datestr(day));

market = getMarketData(dataset, day, config);
model  = calibrateMarket(market, dataset, params_corr, Kcall, Kput, dynamics, lambda_bates);

% Calibrate Kput so that Call(Kcall) - Put(Kput) = 0 at inception
Kput = calibrateKput(market, dataset, params_corr, Kcall, method, dynamics, Nsim, [], baseSeed, lambda_bates);

fprintf('[Day 1 Calibration] Completed -> Fixed Kcall = %.2f | Calibrated Kput = %.4f\n', ...
    Kcall, Kput);

prev_model = model;

%% 5. Main Daily Backtest Loop

fprintf('\n=== Running Daily Simulation Loop ===\n');

for i = 1:nDates
    day       = results.date(i);
    dailySeed = baseSeed + i;

    fprintf('\n------------------------------------------------------------\n');
    fprintf('[Step %3d/%3d] Valuation Date: %s\n', i, nDates, datestr(day));

    % 5.1 Retrieve current market snapshot and calibrate model parameters
    market = getMarketData(dataset, day, config);
    model  = calibrateMarket(market, dataset, params_corr, Kcall, Kput, dynamics, prev_model,lambda_bates);

    % 5.2 Price the two Asian Collar legs (Call - Put)
    % Internally fits the implied volatility smile and runs the selected pricing engine
    pCall   = priceAsianOption(model, market, dataset, Kcall, 'Call', method, dynamics, Nsim, dailySeed);
    pPut    = priceAsianOption(model, market, dataset, Kput,  'Put',  method, dynamics, Nsim, dailySeed);
    pCollar = pCall - pPut;

    results.callPrice(i)   = pCall;
    results.putPrice(i)    = pPut;
    results.collarPrice(i) = pCollar;

    fprintf('  [Pricing]  Call: %.4f | Put: %.4f | Collar (Call - Put): %.4f\n', ...
        pCall, pPut, pCollar);


    % 5.3 Preserve positions held before option expiration
    positions_before_expiry = active_positions;

    % 5.4 Settle expired European options
    [active_positions, expiryCashFlow, expiryInfo] = ...
        SettleExpiredOptions(active_positions, market, dataset, config, hedging_params.notional_contract);

    % 5.5 Compute gross daily PnL using pre-expiration positions
    if i > 1
        results.dailyPnL(i) = ComputePnL( ...
            positions_before_expiry, market, prev_market, ...
            pCollar, prev_pCollar, -1, expiryInfo, hedging_params);
    else
        results.dailyPnL(i) = 0;
    end    

    

    
    %% 5.6 Hedge Rebalancing or Final Portfolio Liquidation

    if i == nDates

        % Close all remaining hedging positions
        positions_before_close = active_positions;

        active_positions.futures.F1.quantity = 0;
        active_positions.futures.F2.quantity = 0;
        active_positions.options.quantity(:) = 0;

        % Settle closing trades and update cash balance
        [net_balance, transactionCosts, interestPnL] = UpdateNetBalance( ...
            net_balance, market.SofrRate, ...
            positions_before_close, active_positions, ...
            market, prev_market, hedging_params.notional_contract);

        fprintf('[%s] Final hedging portfolio liquidation.\n', ...
            datestr(day));

     elseif i > 1
    
         [active_positions, net_balance, hedging_params, transactionCosts, interestPnL] = hedgePortfolio( ...              
             active_positions, net_balance, model, market, dataset, Kcall, Kput, ...
             hedging_params, method, dynamics, Nsim, dailySeed, prev_market);
    
     else
    
         [active_positions, net_balance, hedging_params, transactionCosts, interestPnL] = hedgePortfolio( ...
            active_positions, net_balance, model, market, dataset, Kcall, Kput, ...
            hedging_params, method, dynamics, Nsim, dailySeed);
    end 
      


    % Settle expired European options in cash
    net_balance = net_balance + expiryCashFlow;

    % 5.5 Record execution costs, accrued interest, net PnL, and end-of-day holdings
    TC = transactionCosts.options + transactionCosts.futures;

    results.transactionCosts(i) = TC;
    results.interestPnL(i)      = interestPnL;
    results.dailyPnL_net(i)     = results.dailyPnL(i) - TC + interestPnL;
    results.netBalance(i)       = net_balance;

    results.F1_qty(i)  = active_positions.futures.F1.quantity;
    results.F2_qty(i)  = active_positions.futures.F2.quantity;
    results.options{i} = active_positions.options;

    fprintf('  [PnL/Cash] Gross PnL: %+.4f | TC: %.4f | Interest: %+.4f | Net PnL: %+.4f | Cash: %.4f\n', ...
        results.dailyPnL(i), TC, interestPnL, results.dailyPnL_net(i), net_balance);

    % 5.6 Store current state as reference for the next trading day
    prev_market    = market;
    prev_positions = active_positions;
    prev_pCollar   = pCollar;
    prev_model     = model;
end

%% 6. Performance Evaluation and Visualization

fprintf('\n=== Backtest Completed. Evaluating Metrics and Generating Plots ===\n');

metrics = evaluateBacktest(results);
plotBacktestResults(results, metrics);

% Plot historical trajectories of underlying futures F1 and F2
histF1 = market.FuturesHistory.F1;
histF2 = market.FuturesHistory.F2;

figure('Name', 'Historical Futures F1 and F2', 'Color', 'w');
plot(histF1.date, histF1.underlying_settlement, 'b-',  'LineWidth', 1.5, 'DisplayName', 'Future 1 (F1)'); hold on;
plot(histF2.date, histF2.underlying_settlement, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Future 2 (F2)');

grid on;
legend('Location', 'best');
xlabel('Date');
ylabel('Futures Price');
title(sprintf('Historical Futures Trajectories (as of %s)', string(market.ValuationDate)));
