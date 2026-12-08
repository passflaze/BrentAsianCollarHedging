function plotBacktestResults(results, metrics)
% PLOTBACKTESTRESULTS Generates diagnostic plots for hedging performance,
% squared PnL error, futures & individual option positions, cash account,
% and collar valuation.

    dates    = results.date;
    pnl      = results.dailyPnL_net;
    cumPnL   = cumsum(fillmissing(pnl, 'constant', 0));
    unhedged = - 1e6 * (results.collarPrice - results.collarPrice(1));

    [optMatrix, optLabels] = unpackOptionPositions(results);

    %% Figure 1: Hedging Performance & PnL Diagnostics
    figure('Name', 'Hedging Performance', 'Color', 'w', 'Position', [100, 100, 1000, 750]);

    % 1.1 Cumulative PnL: Hedged vs Unhedged
    subplot(3, 1, 1);
    plot(dates, unhedged, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.2, 'DisplayName', 'Unhedged Collar PnL'); hold on;
    plot(dates, cumPnL,   'b-', 'LineWidth', 1.6, 'DisplayName', 'Hedged Portfolio Cum. PnL');
    yline(0, 'k-', 'HandleVisibility', 'off');
    grid on; legend('Location', 'best');
    ylabel('Cumulative PnL');
    title(sprintf('Hedging Performance — MSE: %.5e | RMSE: %.4e | Effectiveness: %.1f%%', ...
        metrics.MSE, metrics.RMSE, 100 * metrics.hedgingEffectiveness));

    % 1.2 Daily PnL & Squared PnL (Target Loss)
    subplot(3, 1, 2);
    yyaxis left
    bar(dates, pnl, 'FaceColor', [0.2 0.5 0.8], 'EdgeColor', 'none', 'DisplayName', 'Daily PnL');
    ylabel('Daily PnL');
    yyaxis right
    plot(dates, pnl.^2, 'r-', 'LineWidth', 1.2, 'DisplayName', 'Daily PnL^2');
    ylabel('PnL^2');
    grid on; legend('Location', 'best');
    title('Daily PnL and Squared Error Contribution');

    % 1.3 Distribution of Daily PnL
    subplot(3, 1, 3);
    histogram(pnl, 25, 'FaceColor', [0.2 0.5 0.8], 'EdgeColor', 'w'); hold on;
    xline(0, 'k--', 'LineWidth', 1.2);
    xline(metrics.meanDailyPnL, 'r-', 'LineWidth', 1.5, 'Label', 'Mean');
    grid on;
    xlabel('Daily PnL'); ylabel('Frequency');
    title('Daily PnL Distribution');

    %% Figure 2: Portfolio Positions (Futures & Options), Net Balance & Collar
    figure('Name', 'Portfolio & Cash Evolution', 'Color', 'w', 'Position', [150, 80, 1000, 850]);

    % 2.1 Active Futures Positions
    subplot(4, 1, 1);
    plot(dates, results.F1_qty, 'b-', 'LineWidth', 1.4, 'DisplayName', 'F1 Quantity'); hold on;
    plot(dates, results.F2_qty, 'r-', 'LineWidth', 1.4, 'DisplayName', 'F2 Quantity');
    yline(0, 'k:', 'HandleVisibility', 'off');
    grid on; legend('Location', 'best');
    ylabel('Contracts');
    title('Active Futures Positions');

    % 2.2 Active Hedging Options (Individual Tickers & Types)
    subplot(4, 1, 2);
    if isempty(optMatrix)
        text(0.5, 0.5, 'No Hedging Options Traded (Delta-Only Hedge)', ...
            'HorizontalAlignment', 'center', 'Units', 'normalized');
    else
        hold on;
        for k = 1:numel(optLabels)
            plot(dates, optMatrix(:, k), 'LineWidth', 1.3, 'DisplayName', optLabels(k));
        end
        yline(0, 'k:', 'HandleVisibility', 'off');
        legend('Location', 'best');
    end
    grid on;
    ylabel('Contracts');
    title('Active Hedging Option Positions by Ticker & Type');

    % 2.3 Net Balance (Cash Account)
    subplot(4, 1, 3);
    plot(dates, results.netBalance, 'k-', 'LineWidth', 1.5);
    yline(0, 'k:', 'HandleVisibility', 'off');
    grid on;
    ylabel('Cash Balance');
    title('Net Balance (Cash Account)');

    % 2.4 Collar & Legs Valuation
    subplot(4, 1, 4);
    plot(dates, results.collarPrice, 'k-',  'LineWidth', 1.6, 'DisplayName', 'Collar (Call - Put)'); hold on;
    plot(dates, results.callPrice,   'b--', 'LineWidth', 1.0, 'DisplayName', 'Call Leg');
    plot(dates, results.putPrice,    'r--', 'LineWidth', 1.0, 'DisplayName', 'Put Leg');
    yline(0, 'k:', 'HandleVisibility', 'off');
    grid on; legend('Location', 'best');
    xlabel('Date'); ylabel('Price');
    title('Asian Collar Valuation');
end