function metrics = evaluateBacktest(results)
% EVALUATEBACKTEST Computes summary performance metrics for the hedging
% backtest, including contract-level option turnover, and prints a report.

    pnl     = results.dailyPnL_net;
    collar  = results.collarPrice;
    dCollar = 1e6 * [0; diff(collar)];

    % Core hedging metrics
    metrics.MSE          = mean(pnl.^2, 'omitnan');
    metrics.RMSE         = sqrt(metrics.MSE);
    metrics.cumPnL       = sum(pnl, 'omitnan');
    metrics.meanDailyPnL = mean(pnl, 'omitnan');
    metrics.stdDailyPnL  = std(pnl, 'omitnan');
    metrics.maxAbsPnL    = max(abs(pnl), [], 'omitnan');

    % Variance reduction (Hedging Effectiveness)
    varUnhedged = var(dCollar, 'omitnan');
    varHedged   = var(pnl, 'omitnan');
    if varUnhedged > 0
        metrics.hedgingEffectiveness = 1 - (varHedged / varUnhedged);
    else
        metrics.hedgingEffectiveness = NaN;
    end

    % Futures turnover
    metrics.turnoverF1 = sum(abs(diff(results.F1_qty)), 'omitnan');
    metrics.turnoverF2 = sum(abs(diff(results.F2_qty)), 'omitnan');

    % Exact option turnover across every individual ticker & type
    [optMatrix, optLabels]   = unpackOptionPositions(results);
    metrics.nUniqueOptions   = numel(optLabels);
    if isempty(optMatrix)
        metrics.turnoverOptions = 0;
    else
        % Include initial day-1 opening trades + all subsequent daily changes
        optTrades = [abs(optMatrix(1, :)); abs(diff(optMatrix, 1, 1))];
        metrics.turnoverOptions = sum(optTrades, 'all', 'omitnan');
    end

    % Print summary report
    fprintf('\n================ BACKTEST SUMMARY ================\n');
    fprintf('MSE (Mean Squared PnL)   : %.6e\n', metrics.MSE);
    fprintf('RMSE (Daily PnL)         : %.4e\n', metrics.RMSE);
    fprintf('Cumulative PnL           : %.4e\n', metrics.cumPnL);
    fprintf('Mean Daily PnL           : %.5e\n', metrics.meanDailyPnL);
    fprintf('Std Daily PnL            : %.4e\n', metrics.stdDailyPnL);
    fprintf('Max |Daily PnL|          : %.4e\n', metrics.maxAbsPnL);
    fprintf('Hedging Effectiveness    : %.2f%%\n', 100 * metrics.hedgingEffectiveness);
    fprintf('Turnover Futures (F1/F2) : %.2e / %.2e\n', metrics.turnoverF1, metrics.turnoverF2);
    fprintf('Turnover Options (%d ids) : %.2e\n', metrics.nUniqueOptions, metrics.turnoverOptions);
    fprintf('Final Net Balance        : %.4e\n', results.netBalance(end));
    fprintf('==================================================\n\n');
end