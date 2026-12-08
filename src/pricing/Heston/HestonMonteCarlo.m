function [price, ci, se] = HestonMonteCarlo(market, model, dataset, K, type, Nsim, debug, antithetic, control_variate)
% HESTONMONTECARLO Prices a (possibly seasoned) Asian Call or Put on a two-leg
% futures basket under the correlated 4D Heston stochastic volatility model.
%
% Inputs:
%   market          - Struct from getMarketData (ValuationDate, SofrRate, F1, F2, nRealized, realizedFixings)
%   model           - Struct from calibrateHeston / calibrateMarket (.rho, .heston)
%   dataset         - Struct containing .fixingCalendar (table with fixingDate, legIndex) and .sofr
%   K               - Fixed basket option strike (scalar)
%   type            - Option type: "Call" or "Put" (case-insensitive)
%   Nsim            - Number of Monte Carlo paths (scalar integer)
%   debug           - (Optional) Boolean flag; if true, prints step-by-step timings and
%                     plots diagnostic trajectories for variance, log-returns, and payoffs
%   antithetic      - (Optional) Boolean flag; if true, uses antithetic variates
%   control_variate - (Optional) Boolean flag; if true, applies arithmetic average control variate
%
% Outputs:
%   price           - Discounted Monte Carlo option price
%   ci              - 1x2 vector [lower, upper] for the 95% confidence interval
%   se              - Monte Carlo standard error

    if nargin < 7 || isempty(debug)
        debug = false;
    end
    if nargin < 8 || isempty(antithetic)
        antithetic = false;
    end
    if nargin < 9 || isempty(control_variate)
        control_variate = false;
    end

    if antithetic
        N_half = floor(Nsim / 2);
        Nsim   = 2 * N_half;
    end

    t_total_start = tic;
    t_step        = tic;

    %% 1. Setup Dates, Discount Factor & Dynamic Future Fixings
    t0 = market.ValuationDate;
    T  = dataset.fixingCalendar.fixingDate(end);
    DF = getDiscountFactor(dataset.sofr, t0, T);

    N_total   = height(dataset.fixingCalendar);
    nRealized = market.nRealized;

    isCall = strcmpi(type, "Call");
    if ~isCall && ~strcmpi(type, "Put")
        error('HestonMonteCarlo:InvalidType', 'Option type must be "Call" or "Put".');
    end

    % Compute time-to-fixing for all dates and keep only strictly future ones (theta > 0)
    allTheta = days(dataset.fixingCalendar.fixingDate - t0) / 365;
    isFuture = (allTheta > 0);
    theta    = allTheta(isFuture);
    nFuture  = numel(theta);

    % Sum of already realized fixings
    if nRealized > 0
        realizedSum = nRealized * market.realizedFixings;
    else
        realizedSum = 0;
    end

    % Edge case: no future fixings left (at or past maturity)
    if nFuture == 0
        A = realizedSum / N_total;
        if isCall
            price = DF * max(A - K, 0);
        else
            price = DF * max(K - A, 0);
        end
        se = 0;
        ci = [price, price];
        if debug
            fprintf('[HestonMonteCarlo] Option fully seasoned (nFuture = 0). Price = %.4f (%.4f s)\n', ...
                    price, toc(t_total_start));
        end
        return;
    end

    % Logical masks on the dynamic future fixing calendar
    futureCalendar = dataset.fixingCalendar(isFuture, :);
    mask1          = (futureCalendar.legIndex == 1);
    mask2          = (futureCalendar.legIndex == 2);

    %% 2. Extract Heston Parameters & Build 4x4 Cholesky Decomposition
    kappa_1 = model.heston.k(1);
    v0_1    = model.heston.sigma0(1)^2;   % Initial variance = sigma0^2
    eta_1   = model.heston.eta(1);
    theta_1 = model.heston.theta(1);
    rho_1   = model.heston.rho(1);

    kappa_2 = model.heston.k(2);
    v0_2    = model.heston.sigma0(2)^2;   % Initial variance = sigma0^2
    eta_2   = model.heston.eta(2);
    theta_2 = model.heston.theta(2);
    rho_2   = model.heston.rho(2);

    if isfield(model.heston, 'x0') && numel(model.heston.x0) >= 2
        x0_1 = model.heston.x0(1);
        x0_2 = model.heston.x0(2);
    else
        x0_1 = 0;
        x0_2 = 0;
    end

    rho_12 = model.rho;
    rho_v  = rho_12;   % Synchronous variance shocks across adjacent legs

    % 4x4 Correlation matrix for [W_v1, W_v2, W_F1, W_F2]
    Sigma = [ 1,             rho_v,         rho_1,         rho_2 * rho_v;
              rho_v,         1,             rho_1 * rho_v, rho_2;
              rho_1,         rho_1 * rho_v, 1,             rho_12;
              rho_2 * rho_v, rho_2,         rho_12,        1 ];

    L = robustCholesky4x4(Sigma);

    time_setup = toc(t_step);

    %% 3 & 4. Daily Variance & Non-Anticipating Log-Returns (Recorded Only at Fixing Dates)
    t_step      = tic;
    dt          = 1 / 365;
    fixing_days = round(days(futureCalendar.fixingDate - t0));
    total_days  = max(fixing_days(end), 1);

    variance_process_1       = zeros(Nsim, total_days + 1);
    variance_process_2       = zeros(Nsim, total_days + 1);
    variance_process_1(:, 1) = v0_1;
    variance_process_2(:, 1) = v0_2;

    x_sim_1 = zeros(Nsim, nFuture);
    x_sim_2 = zeros(Nsim, nFuture);

    x1_curr = repmat(x0_1, Nsim, 1);
    x2_curr = repmat(x0_2, Nsim, 1);

    % Handle any fixing falling on ValuationDate (day == 0)
    fix_ptr = 1;
    while fix_ptr <= nFuture && fixing_days(fix_ptr) == 0
        x_sim_1(:, fix_ptr) = x1_curr;
        x_sim_2(:, fix_ptr) = x2_curr;
        fix_ptr = fix_ptr + 1;
    end

    for d = 1:total_days
        % Correlated 4D standard normal shocks [eps_v1, eps_v2, eps_F1, eps_F2]
        if antithetic
            eps_all = randn(N_half, 4);
            eps_all = [eps_all; -eps_all] * L.';
        else
            eps_all = randn(Nsim, 4) * L.';
        end

        v1_prev = max(variance_process_1(:, d), 0);
        v2_prev = max(variance_process_2(:, d), 0);

        sv1_dt = sqrt(v1_prev * dt);
        sv2_dt = sqrt(v2_prev * dt);

        % Non-anticipating daily log-return updates (preserves martingale property)
        x1_curr = x1_curr - 0.5 * v1_prev * dt + sv1_dt .* eps_all(:, 3);
        x2_curr = x2_curr - 0.5 * v2_prev * dt + sv2_dt .* eps_all(:, 4);

        % Daily Euler step for variances
        variance_process_1(:, d + 1) = v1_prev + kappa_1 * (eta_1 - v1_prev) * dt + ...
            theta_1 * sv1_dt .* eps_all(:, 1);

        variance_process_2(:, d + 1) = v2_prev + kappa_2 * (eta_2 - v2_prev) * dt + ...
            theta_2 * sv2_dt .* eps_all(:, 2);

        % Record log-returns ONLY when 'd' hits a fixing date
        while fix_ptr <= nFuture && fixing_days(fix_ptr) == d
            x_sim_1(:, fix_ptr) = x1_curr;
            x_sim_2(:, fix_ptr) = x2_curr;
            fix_ptr = fix_ptr + 1;
        end
    end

    time_variance = toc(t_step);
    time_logret   = 0;   % Accumulated inline; recorded only at fixing dates

    %% 5. Combine Paths, Compute Payoff, Price & 95% Confidence Interval
    t_step = tic;

    x_sim           = zeros(nFuture, Nsim);
    x_sim(mask1, :) = x_sim_1(:, mask1).';
    x_sim(mask2, :) = x_sim_2(:, mask2).';

    F0_vec        = zeros(nFuture, 1);
    F0_vec(mask1) = market.F1;
    F0_vec(mask2) = market.F2;

    F_paths = F0_vec .* exp(x_sim);

    % Full arithmetic average combining realized fixings and simulated future fixings
    A = (realizedSum + sum(F_paths, 1)) / N_total;

    if isCall
        payoff = max(A - K, 0);
    else
        payoff = max(K - A, 0);
    end
    discountedPayoff = DF * payoff;

    % 1. Antithetic pair averaging (reduces Nsim to N_half)
    if antithetic
        est_vec = 0.5 * (discountedPayoff(1:N_half) + discountedPayoff(N_half + 1 : end));
        A_vec   = 0.5 * (A(1:N_half) + A(N_half + 1 : end));
    else
        est_vec = discountedPayoff;
        A_vec   = A;
    end

    % 2. Control variate adjustment using analytical E[A]
    if control_variate
        exp_A = (realizedSum + market.F1 * sum(mask1) + market.F2 * sum(mask2)) / N_total;
        var_A = var(A_vec);

        if var_A > 1e-12 && any(est_vec > 0)
            cov_mat = cov(est_vec(:), A_vec(:));
            alpha   = -cov_mat(1, 2) / var_A;
            est_vec = est_vec + alpha * (A_vec - exp_A);
        end
    end

    % 3. Final point estimate and confidence interval
    price = mean(est_vec);
    se    = std(est_vec) / sqrt(numel(est_vec));
    ci    = [price - 1.96 * se, price + 1.96 * se];

    time_payoff = toc(t_step);
    time_total  = toc(t_total_start);

    %% 6. Diagnostic Timings & Plots (if debug == true)
    if debug
        mean_F1_err = (mean(market.F1 * exp(x_sim_1(:, end))) / market.F1 - 1) * 100;
        mean_F2_err = (mean(market.F2 * exp(x_sim_2(:, end))) / market.F2 - 1) * 100;

        fprintf('\n================================================================================\n');
        fprintf('  HESTON MONTE CARLO DIAGNOSTICS | %s | Type: %s | K = %.2f\n', ...
                datestr(t0, 'yyyy-mm-dd'), upper(string(type)), K);
        fprintf('================================================================================\n');
        fprintf('  Simulation Setup : Nsim = %d | total_days = %d | nFuture = %d (nRealized = %d)\n', ...
                Nsim, total_days, nFuture, nRealized);
        fprintf('  Market & Corr    : F1 = %.2f | F2 = %.2f | DF = %.6f | rho_12 = %.4f\n', ...
                market.F1, market.F2, DF, rho_12);
        fprintf('  Martingale Check : E[F1(T)]/F1 - 1 = %+.3f%% | E[F2(T)]/F2 - 1 = %+.3f%%\n', ...
                mean_F1_err, mean_F2_err);
        fprintf('  ------------------------------------------------------------------------------\n');
        fprintf('  Step Timings:\n');
        fprintf('    1. Setup & 4x4 Cholesky      : %8.4f s  (%5.1f%%)\n', time_setup,    100 * time_setup / time_total);
        fprintf('    2. Daily Variance (Euler)    : %8.4f s  (%5.1f%%)\n', time_variance, 100 * time_variance / time_total);
        fprintf('    3. Fixing-Date Log-Returns   : %8.4f s  (%5.1f%%)\n', time_logret,   100 * time_logret / time_total);
        fprintf('    4. Payoff & Statistics       : %8.4f s  (%5.1f%%)\n', time_payoff,   100 * time_payoff / time_total);
        fprintf('    ----------------------------------------------------------------------------\n');
        fprintf('    TOTAL EXECUTION TIME         : %8.4f s\n', time_total);
        fprintf('  ------------------------------------------------------------------------------\n');
        fprintf('  Result : Price = %.5f | SE = %.5f | 95%% CI = [%.5f, %.5f]\n', ...
                price, se, ci(1), ci(2));
        fprintf('================================================================================\n\n');

        plotHestonDiagnostics(variance_process_1, variance_process_2, ...
                              x_sim_1, x_sim_2, F_paths, A, K, isCall, ...
                              market, model, futureCalendar, fixing_days, dt);
    end
end

%% ========================================================================
%  LOCAL HELPER: Positive-Definite Safeguard for 4x4 Cholesky
%  ========================================================================
function L = robustCholesky4x4(Sigma)
    [L, p] = chol(Sigma, 'lower');
    if p ~= 0
        [V, D] = eig(0.5 * (Sigma + Sigma.'));
        D      = diag(max(diag(D), 1e-8));
        S_psd  = V * D * V.';
        d_inv  = 1 ./ sqrt(diag(S_psd));
        S_corr = (d_inv * d_inv.') .* S_psd;
        L      = chol(S_corr, 'lower');
    end
end

%% ========================================================================
%  LOCAL HELPER: Diagnostic Multi-Panel Plots
%  ========================================================================
function plotHestonDiagnostics(v1_paths, v2_paths, x1_paths, x2_paths, ...
                               F_paths, A, K, isCall, market, model, ...
                               futureCalendar, fixing_days, dt)
    Nsim     = size(v1_paths, 1);
    n_plot   = min(Nsim, 25);   % Number of sample trajectories to display
    idx_plot = round(linspace(1, Nsim, n_plot));

    total_days = size(v1_paths, 2) - 1;
    t_days     = 0:total_days;
    t_years    = t_days * dt;

    kappa_1 = model.heston.k(1);
    v0_1    = model.heston.sigma0(1)^2;
    eta_1   = model.heston.eta(1);

    kappa_2 = model.heston.k(2);
    v0_2    = model.heston.sigma0(2)^2;
    eta_2   = model.heston.eta(2);

    % Analytical CIR expected variance E[v(t)] = eta + (v0 - eta) * exp(-kappa * t)
    ev1_theo = eta_1 + (v0_1 - eta_1) * exp(-kappa_1 * t_years);
    ev2_theo = eta_2 + (v0_2 - eta_2) * exp(-kappa_2 * t_years);

    fix_dates = futureCalendar.fixingDate;
    mask1     = (futureCalendar.legIndex == 1);
    mask2     = (futureCalendar.legIndex == 2);

    figure('Name', sprintf('Heston Monte Carlo Diagnostics (%s)', datestr(market.ValuationDate, 'yyyy-mm-dd')), ...
           'Color', 'w', 'Position', [80, 80, 1450, 820]);

    % --- Panel 1: Leg 1 Daily Variance Paths ---
    subplot(2, 3, 1);
    plot(t_days, v1_paths(idx_plot, :).', 'Color', [0.2 0.5 0.8 0.30], 'LineWidth', 0.9);
    hold on; grid on;
    p1 = plot(t_days, mean(v1_paths, 1), 'b-', 'LineWidth', 2.0, 'DisplayName', 'MC Mean E[v_1(t)]');
    p2 = plot(t_days, ev1_theo, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Theoretical CIR Mean');
    xline(fixing_days(1), 'k:', 'LineWidth', 1.2, 'DisplayName', '1st Fixing');
    xlabel('Days from Valuation Date');
    ylabel('Variance v_1(t)');
    title(sprintf('Leg 1 Variance (%d paths | v_0=%.3f, \\eta_1=%.3f)', n_plot, v0_1, eta_1));
    legend([p1, p2], 'Location', 'best');
    hold off;

    % --- Panel 2: Leg 2 Daily Variance Paths ---
    subplot(2, 3, 2);
    plot(t_days, v2_paths(idx_plot, :).', 'Color', [0.2 0.65 0.45 0.30], 'LineWidth', 0.9);
    hold on; grid on;
    p1 = plot(t_days, mean(v2_paths, 1), 'Color', [0 0.45 0.25], 'LineWidth', 2.0, 'DisplayName', 'MC Mean E[v_2(t)]');
    p2 = plot(t_days, ev2_theo, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Theoretical CIR Mean');
    xline(fixing_days(1), 'k:', 'LineWidth', 1.2, 'DisplayName', '1st Fixing');
    xlabel('Days from Valuation Date');
    ylabel('Variance v_2(t)');
    title(sprintf('Leg 2 Variance (%d paths | v_0=%.3f, \\eta_2=%.3f)', n_plot, v0_2, eta_2));
    legend([p1, p2], 'Location', 'best');
    hold off;

    % --- Panel 3: Cumulative Log-Returns at Fixing Dates ---
    subplot(2, 3, 3);
    plot(fix_dates, x1_paths(idx_plot, :).', 'Color', [0.2 0.5 0.8 0.30], 'LineWidth', 0.9);
    hold on; grid on;
    plot(fix_dates, x2_paths(idx_plot, :).', 'Color', [0.85 0.4 0.2 0.25], 'LineWidth', 0.9);
    pm1 = plot(fix_dates, mean(x1_paths, 1), 'b-', 'LineWidth', 2.0, 'DisplayName', 'Mean x_1(t)');
    pm2 = plot(fix_dates, mean(x2_paths, 1), 'Color', [0.85 0.33 0.1], 'LineStyle', '--', 'LineWidth', 2.0, 'DisplayName', 'Mean x_2(t)');
    yline(0, 'k:');
    xlabel('Fixing Date');
    ylabel('Cumulative Log-Return x(t)');
    title(sprintf('Log-Returns at Fixing Dates (%d sample paths)', n_plot));
    legend([pm1, pm2], 'Location', 'best');
    hold off;

    % --- Panel 4: Simulated Futures Prices on Active Fixing Legs ---
    subplot(2, 3, 4);
    if any(mask1)
        plot(fix_dates(mask1), F_paths(mask1, idx_plot), 'o-', 'Color', [0.2 0.5 0.8 0.35], 'MarkerSize', 3);
        hold on;
    end
    if any(mask2)
        plot(fix_dates(mask2), F_paths(mask2, idx_plot), 's-', 'Color', [0.85 0.4 0.2 0.35], 'MarkerSize', 3);
        hold on;
    end
    grid on;
    yline(market.F1, 'b--', sprintf('F_1(0) = %.2f', market.F1), 'LabelHorizontalAlignment', 'left');
    yline(market.F2, 'r--', sprintf('F_2(0) = %.2f', market.F2), 'LabelHorizontalAlignment', 'left');
    yline(K, 'k-', sprintf('Strike K = %.2f', K), 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'right');
    xlabel('Fixing Date');
    ylabel('Simulated Futures Price (USD)');
    title('Simulated Futures Strip on Fixing Dates');
    hold off;

    % --- Panel 5: Terminal Arithmetic Average Distribution ---
    subplot(2, 3, 5);
    histogram(A, 60, 'Normalization', 'pdf', 'FaceColor', [0.25 0.55 0.80], 'EdgeColor', 'none', 'FaceAlpha', 0.75);
    hold on; grid on;
    xline(K, 'r-', sprintf('Strike K = %.2f', K), 'LineWidth', 2.0, 'LabelVerticalAlignment', 'top');
    xline(mean(A), 'k--', sprintf('E[A] = %.2f', mean(A)), 'LineWidth', 1.6, 'LabelVerticalAlignment', 'bottom');
    itm_prob = mean((isCall & (A > K)) | (~isCall & (A < K))) * 100;
    xlabel('Terminal Arithmetic Average A (USD)');
    ylabel('Probability Density');
    title(sprintf('Basket Average A Distribution (ITM Prob = %.1f%%)', itm_prob));
    hold off;

    % --- Panel 6: Joint Terminal Log-Return Scatter (Cross-Asset Correlation) ---
    subplot(2, 3, 6);
    n_scat   = min(Nsim, 2000);
    idx_scat = round(linspace(1, Nsim, n_scat));
    scatter(x1_paths(idx_scat, end), x2_paths(idx_scat, end), 10, [0.2 0.45 0.75], 'filled', 'MarkerFaceAlpha', 0.35);
    hold on; grid on;
    emp_corr = corr(x1_paths(:, end), x2_paths(:, end));
    xlabel('Terminal Log-Return x_1(T)');
    ylabel('Terminal Log-Return x_2(T)');
    title(sprintf('Joint Log-Returns (Input \\rho_{12}=%.3f | Emp=%.3f)', ...
          model.rho, emp_corr));
    hold off;
end