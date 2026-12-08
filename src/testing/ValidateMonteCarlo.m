function [mse, results] = ValidateMonteCarlo(market, model, dataset, Nsim)
% TESTMONTECARLO Verifica il pricer MonteCarlo su tutti gli strike disponibili
% per le Call di leg1 (1 solo fixing a scadenza), calcola l'MSE e plotta l'errore.

    if nargin < 4, Nsim = 1e5; end

    % 1. Estrai tutte le Call valide su leg1 e ordinale per strike
    calls = market.OptionsLeg1(strcmpi(market.OptionsLeg1.option_type, 'Call'), :); % adatta i nomi colonna se diversi
    calls = sortrows(calls, 'strike');
    nK    = height(calls);

    % Pre-allocazione vettori risultati
    K_vec     = calls.strike;
    mkt_price = calls.mid;
    mc_price  = NaN(nK, 1);
    se_vec    = NaN(nK, 1);
    in_ci     = false(nK, 1);

    % Setup fisso del market fittizio (nessun fixing già realizzato)
    market_test           = market;
    market_test.nRealized = 0;

    % 2. Ciclo su tutti gli strike
    for j = 1:nK
        K_j   = K_vec(j);
        T_opt = calls.expiration(j); % scadenza dell'opzione

        % Dataset ridotto a 1 solo fixing = T_opt su leg1
        dataset_test = dataset;
        dataset_test.fixingCalendar = table(T_opt, 1, 'VariableNames', {'fixingDate', 'legIndex'});

        % Volatilità implicita sullo smile in K_j (con flat extrapolation sulle code)
        K_clamped  = min(max(K_j, model.smile_leg1.K(1)), model.smile_leg1.K(end));
        sigma_j    = pchip(model.smile_leg1.K, model.smile_leg1.IV, K_clamped);

        model_test = model;
        model_test.sigma_impliedCall = [sigma_j, sigma_j];

        % Chiamata alla funzione MonteCarlo ORIGINALE
        [mc_price(j), ci, se_vec(j)] = MonteCarlo(market_test, model_test, dataset_test, K_j, "Call", Nsim);
        in_ci(j) = (mkt_price(j) >= ci(1)) && (mkt_price(j) <= ci(2));
    end

    % 3. Calcolo metriche di errore
    err  = mc_price - mkt_price;
    mse  = mean(err.^2);
    rmse = sqrt(mse);

    fprintf('=== Monte Carlo Sanity Check (%d strikes, Nsim = %d) ===\n', nK, Nsim);
    fprintf('MSE            : %.8f\n', mse);
    fprintf('RMSE           : %.6f\n', rmse);
    fprintf('Max |Error|    : %.6f\n', max(abs(err)));
    fprintf('Inside 95%% CI  : %d / %d (%.1f%%)\n', sum(in_ci), nK, 100 * mean(in_ci));

    results = table(K_vec, mkt_price, mc_price, err, se_vec, in_ci, ...
        'VariableNames', {'K', 'MarketPrice', 'MCPrice', 'Error', 'SE', 'InsideCI'});

    % 4. Plot: confronto prezzi + errore con banda di confidenza 95%
    figure('Name', 'Monte Carlo Sanity Check', 'Color', 'w');

    subplot(2, 1, 1);
    plot(K_vec, mkt_price, 'ko-', 'LineWidth', 1.2, 'MarkerSize', 5, 'DisplayName', 'Market Price'); hold on;
    plot(K_vec, mc_price,  'rx--', 'LineWidth', 1.2, 'MarkerSize', 6, 'DisplayName', 'Monte Carlo');
    xline(market.F1, '--b', 'F_1 (ATM)', 'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
    grid on; legend('Location', 'northeast');
    ylabel('Option Price');
    title(sprintf('European Call Check (Leg 1) — MSE = %.2e, RMSE = %.4f', mse, rmse));

    subplot(2, 1, 2);
    plot(K_vec, err, 'b.-', 'LineWidth', 1.2, 'MarkerSize', 10, 'DisplayName', 'MC - Market'); hold on;
    plot(K_vec,  1.96 * se_vec, 'r--', 'LineWidth', 1, 'DisplayName', '+95% MC CI');
    plot(K_vec, -1.96 * se_vec, 'r--', 'LineWidth', 1, 'HandleVisibility', 'off');
    yline(0, 'k-', 'HandleVisibility', 'off');
    grid on; legend('Location', 'best');
    xlabel('Strike K');
    ylabel('Pricing Error');
end