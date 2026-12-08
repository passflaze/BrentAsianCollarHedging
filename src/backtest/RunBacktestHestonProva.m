%% 1. Setup e Caricamento Dati
clc; clear; close all;
addpath(genpath('src')); % Aggiunge tutte le sottocartelle di 'src' al path di MATLAB

load(fullfile("data", "clean", "dataset_train.mat"), "dataset");
load(fullfile("data", "clean", "config.mat"), "config");

%% 2. Parametri Iniziali e Pre-allocazione
% Parametri per stimare la correlazione tra i due futures (EWMA)
params_corr.rho0   = 0.99;
params_corr.lambda = 0.70;
params_corr.minObs = 20;
params_corr.maxObs = 60;

% Parametri per la strategia di hedging
hedging_params = struct();
hedging_params.last_hedge = NaT;
hedging_params.hedge_time = 7;
hedging_params.methods = "DailyDelta";

% Parametri pricing
dynamics = "heston";
method = "montecarlo";
Nsim = 1e5;

% Strike del Collar:
% Kcall è fissato da contratto, Kput lo calcoliamo il Giorno 1 per avere un collar a costo zero
Kcall = 78;
Kput  = NaN;

% Date del backtest: usiamo 'union' così non perdiamo gli ultimi giorni del fixing period
% nel caso in cui il primo future (F1) scada prima del secondo (F2)
allDates       = union(dataset.futures.F1.date, dataset.futures.F2.date);
valuationDates = allDates(allDates >= config.startDate & allDates <= config.endDate);
nDates         = numel(valuationDates);

% Creiamo subito la tabella finale piena di NaN (più veloce e pulito rispetto a ingrandirla nel ciclo)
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

% Stato iniziale del portafoglio (vuoto prima di iniziare il Giorno 1)
active_positions.futures.F1.quantity = 0;
active_positions.futures.F2.quantity = 0;
active_positions.options = table( ...
    strings(0, 1), strings(0, 1), zeros(0, 1), ...
    'VariableNames', {'option_ticker', 'option_type', 'quantity'});

net_balance = 0; % Conto cassa (soldi spesi/incassati facendo hedging)

%% 3. Compute Kput
baseSeed = 0;
day      = results.date(1);
market   = getMarketData(dataset, day, config);
model    = calibrateMarket(market, dataset, params_corr, Kcall, Kput, dynamics);

Kput = calibrateKput(market, dataset, params_corr, Kcall, method, "gbm", Nsim, 1, baseSeed);

prev_model = model;

%% 4. Selezione Date Significative e Ciclo del Backtest
firstFixDate  = dataset.fixingCalendar.fixingDate(1);
idx_fix_entry = find(results.date >= firstFixDate, 1, 'first');

if isempty(idx_fix_entry)
    % Fallback nel caso in cui l'intervallo non contenga date di fixing
    idx_pre  = 1:10:nDates;
    idx_fix  = [];
    idx_edge = [1, nDates];
else
    % ~2 date al mese prima del fixing month (ogni 10 giorni lavorativi)
    idx_pre  = 1:10:(idx_fix_entry - 1);
    % ~2-3 date a settimana durante il mese di fixing (ogni 2 giorni lavorativi)
    idx_fix  = idx_fix_entry:2:nDates;
    % Date critiche di transizione e scadenza
    idx_edge = [1, idx_fix_entry - 1, idx_fix_entry, nDates - 2, nDates - 1, nDates];
end

testIndices = unique([idx_pre, idx_fix, idx_edge]);
testIndices = testIndices(testIndices >= 1 & testIndices <= nDates);
nTest       = numel(testIndices);

fprintf('Avvio test backtest su %d date selezionate (su %d totali) | Nsim = %d...\n', ...
        nTest, nDates, Nsim);

for step = 1:nTest
    i = testIndices(step);
    t_iter = tic;

    day       = results.date(i);
    dailySeed = baseSeed + i;
    market    = getMarketData(dataset, day, config);

    fprintf('[%2d/%2d] Data: %s (idx=%3d) | nRealized=%2d | F1=%.2f, F2=%.2f ... ', ...
            step, nTest, string(day, 'yyyy-MM-dd'), i, market.nRealized, market.F1, market.F2);

    model = calibrateMarket(market, dataset, params_corr, Kcall, Kput, dynamics, prev_model);

    % 4.1 Prezza le due gambe del Collar
    pCall   = priceAsianOption(model, market, dataset, Kcall, 'Call', method, dynamics, Nsim, dailySeed);
    pPut    = priceAsianOption(model, market, dataset, Kput,  'Put',  method, dynamics, Nsim, dailySeed);
    pCollar = pCall - pPut;

    % Salva i prezzi di oggi nella tabella
    results.callPrice(i)   = pCall;
    results.putPrice(i)    = pPut;
    results.collarPrice(i) = pCollar;

    % 4.2 Calcola il PnL usando le posizioni aperte allo step precedente
    if step > 1
        results.dailyPnL(i) = ComputePnL(active_positions, market, prev_market, pCollar, prev_pCollar);
    else
        results.dailyPnL(i) = 0; % Il primo giorno non avevamo ancora posizioni aperte
    end

    % 4.3 Calcola le Greche e ribilancia il portafoglio
    if step > 1
        [active_positions, net_balance, hedging_params, transactionCosts, interestPnL] = hedgePortfolio( ...
            active_positions, net_balance, model, market, dataset, Kcall, Kput, ...
            hedging_params, method, dynamics, Nsim, dailySeed, prev_market);
    else
        [active_positions, net_balance, hedging_params, transactionCosts, interestPnL] = hedgePortfolio( ...
            active_positions, net_balance, model, market, dataset, Kcall, Kput, ...
            hedging_params, method, dynamics, Nsim, dailySeed);
    end

    TC = transactionCosts.options + transactionCosts.futures;

    results.transactionCosts(i) = TC;
    results.interestPnL(i)      = interestPnL;
    results.dailyPnL_net(i)     = results.dailyPnL(i) - TC + interestPnL;
    results.netBalance(i)       = net_balance;

    results.F1_qty(i)  = active_positions.futures.F1.quantity;
    results.F2_qty(i)  = active_positions.futures.F2.quantity;
    results.options{i} = active_positions.options;

    % Salva lo stato corrente per lo step successivo
    prev_market    = market;
    prev_positions = active_positions;
    prev_pCollar   = pCollar;
    prev_model     = model;

    fprintf('Collar=%.4f | F1_qty=%.4f, F2_qty=%.4f (%.2fs)\n', ...
            pCollar, results.F1_qty(i), results.F2_qty(i), toc(t_iter));
end

%% 5. Analisi Risultati e Grafici
metrics = evaluateBacktest(results);
plotBacktestResults(results, metrics);

%% 6. Plot Storico Futures
histF1 = market.FuturesHistory.F1;
histF2 = market.FuturesHistory.F2;

figure('Name', 'Storico Futures F1 e F2', 'Color', 'w');
plot(histF1.date, histF1.underlying_settlement, 'b-',  'LineWidth', 1.5, 'DisplayName', 'Future 1 (F1)'); hold on;
plot(histF2.date, histF2.underlying_settlement, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Future 2 (F2)');

grid on;
legend('Location', 'best');
xlabel('Date');
ylabel('Futures Price');
title(sprintf('Andamento Storico Futures (al %s)', string(market.ValuationDate)));