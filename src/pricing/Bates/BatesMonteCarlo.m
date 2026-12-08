function [price, ci, se] = BatesMonteCarlo(market, model, dataset, K, type, Nsim, debug, antithetic, control_variate)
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


    %% Bates logic (Merton Gaussian Jumps — Pre-simulated Sparse Jump Grids)
    lambda_1 = model.bates.lambda(1);
    lambda_2 = model.bates.lambda(min(2, numel(model.bates.lambda)));

    mu_1     = model.bates.merton.mu(1);
    delta_1  = model.bates.merton.delta(1);
    mu_2     = model.bates.merton.mu(min(2, numel(model.bates.merton.mu)));
    delta_2  = model.bates.merton.delta(min(2, numel(model.bates.merton.delta)));

    % Martingale drift compensators: beta_i = lambda_i * (E[exp(Y_i)] - 1)
    if isfield(model.bates, 'beta') && numel(model.bates.beta) >= 2
        beta_1 = model.bates.beta(1);
        beta_2 = model.bates.beta(2);
    else
        beta_1 = lambda_1 * (exp(mu_1 + 0.5 * delta_1^2) - 1);
        beta_2 = lambda_2 * (exp(mu_2 + 0.5 * delta_2^2) - 1);
    end

    % Split horizon into common window [1, last_day_1] and Leg-2-only window (last_day_1, total_days]
    if any(mask1)
        last_day_1 = fixing_days(find(mask1, 1, 'last'));
    else
        last_day_1 = 0;
    end
    T1_sim = last_day_1 * dt;
    T2_rem = max(total_days - last_day_1, 0) * dt;

    if antithetic
        n_base = N_half;
    else
        n_base = Nsim;
    end

    J1_grid = zeros(Nsim, total_days);
    J2_grid = zeros(Nsim, total_days);

    % 1. Synchronous co-jumps on [0, T1] affecting both F1 and F2
    Nt1         = poissrnd(lambda_1 * T1_sim, n_base, 1);
    tot_jumps_1 = sum(Nt1);
    if tot_jumps_1 > 0
        path_idx_1 = repelem((1:n_base).', Nt1);
        day_idx_1  = randi([1, last_day_1], tot_jumps_1, 1);

        L_jump = [1, 0; rho_12, sqrt(max(1 - rho_12^2, 0))];
        Z1     = randn(tot_jumps_1, 2) * L_jump.';

        if antithetic
            path_idx_1 = [path_idx_1; path_idx_1 + n_base];
            day_idx_1  = [day_idx_1;  day_idx_1];
            Z1         = [Z1; -Z1];
        end

        Y1_1 = mu_1 + delta_1 * Z1(:, 1);
        Y2_1 = mu_2 + delta_2 * Z1(:, 2);

        J1_grid = accumarray([path_idx_1, day_idx_1], Y1_1, [Nsim, total_days]);
        J2_grid = accumarray([path_idx_1, day_idx_1], Y2_1, [Nsim, total_days]);
    end

    % 2. Residual jumps on (T1, T2] affecting F2 only
    Nt2         = poissrnd(lambda_2 * T2_rem, n_base, 1);
    tot_jumps_2 = sum(Nt2);
    if tot_jumps_2 > 0
        path_idx_2 = repelem((1:n_base).', Nt2);
        day_idx_2  = randi([last_day_1 + 1, total_days], tot_jumps_2, 1);
        Z2         = randn(tot_jumps_2, 1);

        if antithetic
            path_idx_2 = [path_idx_2; path_idx_2 + n_base];
            day_idx_2  = [day_idx_2;  day_idx_2];
            Z2         = [Z2; -Z2];
        end

        Y2_2    = mu_2 + delta_2 * Z2;
        J2_grid = J2_grid + accumarray([path_idx_2, day_idx_2], Y2_2, [Nsim, total_days]);
    end


    %% Heston logic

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
        x1_curr = x1_curr + (- 0.5 * v1_prev - beta_1) * dt + sv1_dt .* eps_all(:, 3) + J1_grid(:, d);
        x2_curr = x2_curr + (- 0.5 * v2_prev - beta_2) * dt + sv2_dt .* eps_all(:, 4) + J2_grid(:, d);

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

        nz_J1 = J1_grid(J1_grid ~= 0);
        nz_J2 = J2_grid(J2_grid ~= 0);

        fprintf('\n================================================================================\n');
        fprintf('  BATES MONTE CARLO DIAGNOSTICS | %s | Type: %s | K = %.2f\n', ...
                datestr(t0, 'yyyy-mm-dd'), upper(string(type)), K);
        fprintf('================================================================================\n');
        fprintf('  Simulation Setup : Nsim = %d | total_days = %d | nFuture = %d (nRealized = %d)\n', ...
                Nsim, total_days, nFuture, nRealized);
        fprintf('  Market & Corr    : F1 = %.2f | F2 = %.2f | DF = %.6f | rho_12 = %.4f\n', ...
                market.F1, market.F2, DF, rho_12);
        fprintf('  Bates Leg 1      : lambda = %.2f | mu = %+.4f | delta = %.4f | beta = %+.4f\n', ...
                lambda_1, mu_1, delta_1, beta_1);
        fprintf('  Bates Leg 2      : lambda = %.2f | mu = %+.4f | delta = %.4f | beta = %+.4f\n', ...
                lambda_2, mu_2, delta_2, beta_2);
        fprintf('  Jump Counts      : E[N1] = %.3f (Theo: %.3f) | E[N2_rem] = %.3f (Theo: %.3f)\n', ...
                mean(Nt1), lambda_1 * T1_sim, mean(Nt2), lambda_2 * T2_rem);
        if ~isempty(nz_J1)
            fprintf('  Jump Sizes Leg 1 : Emp Mean = %+.4f (Theo: %+.4f) | Emp Std = %.4f (Theo: %.4f)\n', ...
                    mean(nz_J1), mu_1, std(nz_J1), delta_1);
        end
        if ~isempty(nz_J2)
            fprintf('  Jump Sizes Leg 2 : Emp Mean = %+.4f (Theo: %+.4f) | Emp Std = %.4f (Theo: %.4f)\n', ...
                    mean(nz_J2), mu_2, std(nz_J2), delta_2);
        end
        fprintf('  Martingale Check : E[F1(T)]/F1 - 1 = %+.3f%% | E[F2(T)]/F2 - 1 = %+.3f%%\n', ...
                mean_F1_err, mean_F2_err);
        fprintf('  ------------------------------------------------------------------------------\n');
        fprintf('  Step Timings:\n');
        fprintf('    1. Setup & 4x4 Cholesky      : %8.4f s  (%5.1f%%)\n', time_setup,    100 * time_setup / time_total);
        fprintf('    2. Daily Variance & Jumps    : %8.4f s  (%5.1f%%)\n', time_variance, 100 * time_variance / time_total);
        fprintf('    3. Fixing-Date Log-Returns   : %8.4f s  (%5.1f%%)\n', time_logret,   100 * time_logret / time_total);
        fprintf('    4. Payoff & Statistics       : %8.4f s  (%5.1f%%)\n', time_payoff,   100 * time_payoff / time_total);
        fprintf('    ----------------------------------------------------------------------------\n');
        fprintf('    TOTAL EXECUTION TIME         : %8.4f s\n', time_total);
        fprintf('  ------------------------------------------------------------------------------\n');
        fprintf('  Result : Price = %.5f | SE = %.5f | 95%% CI = [%.5f, %.5f]\n', ...
                price, se, ci(1), ci(2));
        fprintf('================================================================================\n\n');

        plotBatesDiagnostics(variance_process_1, variance_process_2, ...
                             x_sim_1, x_sim_2, J1_grid, J2_grid, last_day_1, ...
                             F_paths, A, K, isCall, market, model, ...
                             futureCalendar, fixing_days, dt);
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
%  LOCAL HELPER: Diagnostic Multi-Panel Plots for Bates SVJ Model
%  ========================================================================
function plotBatesDiagnostics(v1_paths, v2_paths, x1_paths, x2_paths, ...
                              J1_grid, J2_grid, last_day_1, ...
                              F_paths, A, K, isCall, market, model, ...
                              futureCalendar, fixing_days, dt)
    Nsim   = size(v1_paths, 1);
    n_plot = min(Nsim, 25);

    % Prioritize paths that experienced at least one jump so jump dynamics are clearly visible
    jump_paths = find(any(J1_grid ~= 0 | J2_grid ~= 0, 2));
    if numel(jump_paths) >= n_plot
        idx_plot = jump_paths(round(linspace(1, numel(jump_paths), n_plot)));
    elseif ~isempty(jump_paths)
        other_paths = setdiff((1:Nsim).', jump_paths);
        idx_plot    = [jump_paths; other_paths(1:(n_plot - numel(jump_paths)))];
    else
        idx_plot = round(linspace(1, Nsim, n_plot));
    end

    total_days = size(v1_paths, 2) - 1;
    t_days     = 0:total_days;
    t_years    = t_days * dt;

    kappa_1 = model.heston.k(1);
    v0_1    = model.heston.sigma0(1)^2;
    eta_1   = model.heston.eta(1);

    kappa_2 = model.heston.k(2);
    v0_2    = model.heston.sigma0(2)^2;
    eta_2   = model.heston.eta(2);

    mu_1    = model.bates.merton.mu(1);
    delta_1 = model.bates.merton.delta(1);
    mu_2    = model.bates.merton.mu(min(2, numel(model.bates.merton.mu)));

    ev1_theo = eta_1 + (v0_1 - eta_1) * exp(-kappa_1 * t_years);
    ev2_theo = eta_2 + (v0_2 - eta_2) * exp(-kappa_2 * t_years);

    fix_dates = futureCalendar.fixingDate;
    mask1     = (futureCalendar.legIndex == 1);
    mask2     = (futureCalendar.legIndex == 2);

    figure('Name', sprintf('Bates SVJ Monte Carlo Diagnostics (%s)', datestr(market.ValuationDate, 'yyyy-mm-dd')), ...
           'Color', 'w', 'Position', [40, 40, 1600, 920]);

    % --- Panel 1: Daily Variance Paths & Analytical CIR Mean ---
    subplot(3, 3, 1);
    plot(t_days, v1_paths(idx_plot, :).', 'Color', [0.2 0.5 0.8 0.25], 'LineWidth', 0.8);
    hold on; grid on;
    p1 = plot(t_days, mean(v1_paths, 1), 'b-', 'LineWidth', 1.8, 'DisplayName', 'MC Mean v_1');
    p2 = plot(t_days, ev1_theo, 'b--', 'LineWidth', 1.5, 'DisplayName', 'CIR Theo v_1');
    p3 = plot(t_days, mean(v2_paths, 1), 'Color', [0 0.55 0.25], 'LineWidth', 1.8, 'DisplayName', 'MC Mean v_2');
    p4 = plot(t_days, ev2_theo, 'r--', 'LineWidth', 1.5, 'DisplayName', 'CIR Theo v_2');
    xlabel('Days from Valuation Date');
    ylabel('Variance v(t)');
    title(sprintf('Variance Processes (v_{0,1}=%.3f, \\eta_1=%.3f)', v0_1, eta_1));
    legend([p1, p2, p3, p4], 'Location', 'best', 'FontSize', 7);
    hold off;

    % --- Panel 2: Jump Timing & Amplitude Timeline (Sample Paths) ---
    subplot(3, 3, 2);
    [p1_sub, d1_sub, y1_sub] = find(J1_grid(idx_plot, :));
    [p2_sub, d2_sub, y2_sub] = find(J2_grid(idx_plot, :));
    hold on; grid on;
    yline(0, 'k-', 'LineWidth', 0.8);
    if last_day_1 > 0
        xline(last_day_1, 'm--', sprintf('T_1 (Day %d)', last_day_1), ...
              'LineWidth', 1.3, 'LabelHorizontalAlignment', 'left');
    end
    h_j1 = []; h_j2 = [];
    if ~isempty(y1_sub)
        h_j1 = stem(d1_sub, y1_sub, 'b', 'filled', 'MarkerSize', 4.5, 'LineWidth', 1.0, 'DisplayName', 'Leg 1 Jumps (Y_1)');
    end
    if ~isempty(y2_sub)
        h_j2 = stem(d2_sub, y2_sub, 'Color', [0.85 0.33 0.1], 'Marker', 'd', ...
                    'MarkerSize', 4.5, 'LineWidth', 1.0, 'DisplayName', 'Leg 2 Jumps (Y_2)');
    end
    xlabel('Simulation Day d');
    ylabel('Jump Log-Amplitude Y');
    title(sprintf('Jump Timing & Amplitudes (%d Sample Paths | %d Events)', n_plot, numel(y1_sub) + numel(y2_sub)));
    if ~isempty(h_j1) && ~isempty(h_j2)
        legend([h_j1, h_j2], 'Location', 'best', 'FontSize', 7.5);
    elseif ~isempty(h_j2)
        legend(h_j2, 'Location', 'best', 'FontSize', 7.5);
    end
    hold off;

    % --- Panel 3: Synchronous Co-Jump Amplitude Scatter (Y1 vs Y2 on [0, T1]) ---
    subplot(3, 3, 3);
    if last_day_1 > 0
        J1_win = J1_grid(:, 1:last_day_1);
        J2_win = J2_grid(:, 1:last_day_1);
        co_mask = (J1_win ~= 0) | (J2_win ~= 0);
        y1_co   = J1_win(co_mask);
        y2_co   = J2_win(co_mask);
    else
        y1_co = [];
        y2_co = [];
    end
    grid on; hold on;
    if numel(y1_co) > 1
        n_j_scat = min(numel(y1_co), 2500);
        idx_j    = round(linspace(1, numel(y1_co), n_j_scat));
        scatter(y1_co(idx_j), y2_co(idx_j), 12, [0.15 0.45 0.75], 'filled', 'MarkerFaceAlpha', 0.45);
        xline(mu_1, 'b--', 'LineWidth', 1.0);
        yline(mu_2, 'r--', 'LineWidth', 1.0);
        emp_j_corr = corr(y1_co, y2_co);
        title(sprintf('Co-Jump Amplitudes on [0, T_1] (Input \\rho=%.3f | Emp=%.3f)', model.rho, emp_j_corr));
    else
        title('Co-Jump Amplitudes on [0, T_1] (No Jumps)');
    end
    xlabel('Leg 1 Jump Size Y_1');
    ylabel('Leg 2 Jump Size Y_2');
    hold off;

    % --- Panel 4: Empirical Jump Size Distribution vs. Theoretical Merton PDF ---
    subplot(3, 3, 4);
    nz_J1 = J1_grid(J1_grid ~= 0);
    hold on; grid on;
    if ~isempty(nz_J1)
        histogram(nz_J1, 45, 'Normalization', 'pdf', 'FaceColor', [0.25 0.55 0.80], ...
                  'EdgeColor', 'none', 'FaceAlpha', 0.7, 'DisplayName', 'Simulated Y_1');
        y_grid = linspace(min(nz_J1) - 0.05, max(nz_J1) + 0.05, 200);
        pdf_th = normpdf(y_grid, mu_1, delta_1);
        plot(y_grid, pdf_th, 'r-', 'LineWidth', 2.0, 'DisplayName', sprintf('N(\\mu=%.3f, \\delta=%.3f)', mu_1, delta_1));
        xline(mu_1, 'k--', 'LineWidth', 1.2, 'DisplayName', '\mu_1');
        legend('Location', 'best', 'FontSize', 7.5);
    end
    xlabel('Jump Log-Size Y_1');
    ylabel('Probability Density');
    title(sprintf('Leg 1 Jump Size Density (N_{jumps} = %d)', numel(nz_J1)));
    hold off;

    % --- Panel 5: Cumulative Log-Returns at Fixing Dates (Showing Jump Steps) ---
    subplot(3, 3, 5);
    plot(fix_dates, x1_paths(idx_plot, :).', 'Color', [0.2 0.5 0.8 0.28], 'LineWidth', 0.9);
    hold on; grid on;
    plot(fix_dates, x2_paths(idx_plot, :).', 'Color', [0.85 0.4 0.2 0.22], 'LineWidth', 0.9);
    pm1 = plot(fix_dates, mean(x1_paths, 1), 'b-', 'LineWidth', 2.0, 'DisplayName', 'Mean x_1(t)');
    pm2 = plot(fix_dates, mean(x2_paths, 1), 'Color', [0.85 0.33 0.1], 'LineStyle', '--', 'LineWidth', 2.0, 'DisplayName', 'Mean x_2(t)');
    yline(0, 'k:');
    xlabel('Fixing Date');
    ylabel('Cumulative Log-Return x(t)');
    title(sprintf('Log-Returns at Fixing Dates (%d Jump Paths)', n_plot));
    legend([pm1, pm2], 'Location', 'best', 'FontSize', 7.5);
    hold off;

    % --- Panel 6: Martingale Drift Verification across All Fixing Dates ---
    subplot(3, 3, 6);
    mtg_1 = mean(exp(x1_paths), 1);
    mtg_2 = mean(exp(x2_paths), 1);
    hold on; grid on;
    plot(fix_dates, mtg_1, 'b-o', 'MarkerSize', 3.5, 'LineWidth', 1.5, 'DisplayName', 'E[F_1(t)] / F_1(0)');
    plot(fix_dates, mtg_2, 'Color', [0.85 0.33 0.1], 'Marker', 's', 'MarkerSize', 3.5, 'LineWidth', 1.5, 'DisplayName', 'E[F_2(t)] / F_2(0)');
    yline(1.0, 'k--', 'LineWidth', 1.3, 'DisplayName', 'Martingale Target (1.0)');
    xlabel('Fixing Date');
    ylabel('Normalized Expected Futures');
    title('Risk-Neutral Martingale Check (Compensator \beta)');
    legend('Location', 'best', 'FontSize', 7.5);
    hold off;

    % --- Panel 7: Simulated Futures Prices on Active Fixing Legs ---
    subplot(3, 3, 7);
    if any(mask1)
        plot(fix_dates(mask1), F_paths(mask1, idx_plot), 'o-', 'Color', [0.2 0.5 0.8 0.32], 'MarkerSize', 3);
        hold on;
    end
    if any(mask2)
        plot(fix_dates(mask2), F_paths(mask2, idx_plot), 's-', 'Color', [0.85 0.4 0.2 0.32], 'MarkerSize', 3);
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

    % --- Panel 8: Terminal Arithmetic Average Distribution ---
    subplot(3, 3, 8);
    histogram(A, 60, 'Normalization', 'pdf', 'FaceColor', [0.25 0.55 0.80], 'EdgeColor', 'none', 'FaceAlpha', 0.75);
    hold on; grid on;
    xline(K, 'r-', sprintf('Strike K = %.2f', K), 'LineWidth', 2.0, 'LabelVerticalAlignment', 'top');
    xline(mean(A), 'k--', sprintf('E[A] = %.2f', mean(A)), 'LineWidth', 1.6, 'LabelVerticalAlignment', 'bottom');
    itm_prob = mean((isCall & (A > K)) | (~isCall & (A < K))) * 100;
    xlabel('Terminal Arithmetic Average A (USD)');
    ylabel('Probability Density');
    title(sprintf('Basket Average A Distribution (ITM Prob = %.1f%%)', itm_prob));
    hold off;

    % --- Panel 9: Joint Terminal Log-Return Scatter (Cross-Asset Correlation) ---
    subplot(3, 3, 9);
    n_scat   = min(Nsim, 2000);
    idx_scat = round(linspace(1, Nsim, n_scat));
    scatter(x1_paths(idx_scat, end), x2_paths(idx_scat, end), 10, [0.2 0.45 0.75], 'filled', 'MarkerFaceAlpha', 0.35);
    hold on; grid on;
    emp_corr = corr(x1_paths(:, end), x2_paths(:, end));
    xlabel('Terminal Log-Return x_1(T)');
    ylabel('Terminal Log-Return x_2(T)');
    title(sprintf('Joint Log-Returns (Input \\rho_{12}=%.3f | Emp=%.3f)', model.rho, emp_corr));
    hold off;
end