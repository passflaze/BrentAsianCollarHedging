function [mse, results, summary] = ValidateMonteCarloBates(market, model, dataset, Nsim, optionType, doPlot, seed)
% VALIDATEMONTECARLOBATES Verifica BatesMonteCarlo su tutti gli strike di Leg 1
% (caso semplificato a 1 fixing a scadenza) confrontando Market, FFTEngine (esatto)
% e le 4 configurazioni di Variance Reduction in basis points (bps di F1):
%   1) Standard MC
%   2) Antithetic Variates (AV)
%   3) Control Variate (CV)
%   4) Antithetic + Control Variate (AV + CV)
%
% Inputs:
%   market     - Struct da getMarketData
%   model      - Struct da calibrateBates / calibrateMarket (.rho, .heston, .bates)
%   dataset    - Struct con .fixingCalendar e .sofr
%   Nsim       - (opzionale) Numero di simulazioni MC (default: 1e5)
%   optionType - (opzionale) 'Call' (default) o 'Put'
%   doPlot     - (opzionale) Booleano per generare i grafici (default: true)
%   seed       - (opzionale) Seed RNG per Common Random Numbers (default: 42)
%
% Outputs:
%   mse        - MSE rispetto a FFT del metodo completo (AV + CV) in bps^2
%   results    - Tabella strike-per-strike con prezzi (USD), errori (bps), SE (bps) e VRF
%   summary    - Tabella riassuntiva delle metriche aggregate in bps per i 4 metodi

    if nargin < 4 || isempty(Nsim),       Nsim = 1e5;          end
    if nargin < 5 || isempty(optionType), optionType = 'Call'; end
    if nargin < 6 || isempty(doPlot),     doPlot = true;       end
    if nargin < 7 || isempty(seed),       seed = 42;           end

    isCall = strcmpi(optionType, 'Call');
    if ~isCall && ~strcmpi(optionType, 'Put')
        error('ValidateMonteCarloBates:InvalidType', 'optionType deve essere "Call" o "Put".');
    end

    if isfield(model, 'bates') && isfield(model.bates, 'jump_model')
        jump_model = lower(strtrim(string(model.bates.jump_model)));
    else
        jump_model = "merton";
    end

    % Fattore di conversione da USD a basis points del sottostante F1 (1 bp = 1e-4 * F1)
    bps_scale = 1e4 / market.F1;

    %% 1. Estrai tutte le opzioni valide su Leg 1 e ordinale per strike
    opts_tbl = market.OptionsLeg1(strcmpi(market.OptionsLeg1.option_type, optionType), :);
    opts_tbl = sortrows(opts_tbl, 'strike');
    nK       = height(opts_tbl);

    K_vec     = opts_tbl.strike;
    moneyness = K_vec / market.F1;
    mkt_price = opts_tbl.mid;
    fft_price = NaN(nK, 1);

    %% 2. Calcolo prezzi esatti semi-analitici tramite FFTEngine (BatesCF)
    delta_x = [];
    delta_z = 0.0025;
    M       = 14;

    x0_1 = 0;
    if isfield(model.heston, 'x0') && ~isempty(model.heston.x0)
        x0_1 = model.heston.x0(1);
    end

    [unique_exp, ~, exp_idx] = unique(opts_tbl.expiration);
    for e = 1:numel(unique_exp)
        idx_e = (exp_idx == e);
        tau_e = days(unique_exp(e) - market.ValuationDate) / 365;

        m1.heston = struct( ...
            'x0',     x0_1, ...
            'sigma0', model.heston.sigma0(1), ...
            'k',      model.heston.k(1), ...
            'theta',  model.heston.theta(1), ...
            'eta',    model.heston.eta(1), ...
            'rho',    model.heston.rho(1), ...
            'ttm',    tau_e);

        m1.bates = struct( ...
            'ttm',        tau_e, ...
            'lambda',     model.bates.lambda(1), ...
            'jump_model', jump_model);

        if jump_model == "merton"
            m1.bates.merton = struct( ...
                'mu',    model.bates.merton.mu(1), ...
                'delta', model.bates.merton.delta(1));
        else
            m1.bates.kou = struct( ...
                'p',         model.bates.kou.p(1), ...
                'eta_plus',  model.bates.kou.eta_plus(1), ...
                'eta_minus', model.bates.kou.eta_minus(1));
        end

        [~, call_prices_e] = FFTEngine(@(u) BatesCF(m1, u), delta_x, delta_z, M, K_vec(idx_e), market.F1);

        if isCall
            fft_price(idx_e) = call_prices_e(:);
        else
            % Put-Call Parity per opzioni futures-style margined (r = 0)
            fft_price(idx_e) = call_prices_e(:) - (market.F1 - K_vec(idx_e));
        end
    end

    %% 3. Valutazione dei 4 metodi Monte Carlo su tutti gli strike (con CRN)
    configs = { ...
        'Standard',   false, false; ...
        'Antithetic', true,  false; ...
        'ControlVar', false, true;  ...
        'AV + CV',    true,  true   };
    nMethods = size(configs, 1);

    mc_mat   = NaN(nK, nMethods);
    se_mat   = NaN(nK, nMethods);
    in_ci    = false(nK, nMethods);
    time_vec = zeros(nMethods, 1);

    market_test           = market;
    market_test.nRealized = 0;

    for m = 1:nMethods
        use_av = configs{m, 2};
        use_cv = configs{m, 3};

        t_m = tic;
        for j = 1:nK
            K_j   = K_vec(j);
            T_opt = opts_tbl.expiration(j);

            dataset_test = dataset;
            dataset_test.fixingCalendar = table(T_opt, 1, 'VariableNames', {'fixingDate', 'legIndex'});

            % Common Random Numbers per confronto equo tra i 4 metodi
            rng(seed + j, 'twister');
            [mc_disc, ci_disc, se_disc] = BatesMonteCarlo( ...
                market_test, model, dataset_test, K_j, optionType, Nsim, false, use_av, use_cv);

            DF_j         = getDiscountFactor(dataset.sofr, market.ValuationDate, T_opt);
            mc_mat(j, m) = mc_disc / DF_j;
            se_mat(j, m) = se_disc / DF_j;
            ci_undisc    = ci_disc / DF_j;

            in_ci(j, m)  = (fft_price(j) >= ci_undisc(1)) && (fft_price(j) <= ci_undisc(2));
        end
        time_vec(m) = toc(t_m);
    end

    %% 4. Conversione errori e SE in basis points (bps) e costruzione tabella summary
    err_bps  = (mc_mat - fft_price) * bps_scale;
    se_bps   = se_mat * bps_scale;

    mse_vec  = mean(err_bps.^2, 1).';
    rmse_vec = sqrt(mse_vec);
    mae_vec  = mean(abs(err_bps), 1).';
    max_vec  = max(abs(err_bps), [], 1).';
    bias_vec = mean(err_bps, 1).';
    mean_se  = mean(se_bps, 1).';
    cov_pct  = 100 * mean(in_ci, 1).';

    % VRF basato sul rapporto delle varianze stimate (SE_std / SE_m)^2 su strike attivi
    active_k = se_mat(:, 1) > 1e-10;
    vrf_vec  = ones(nMethods, 1);
    for m = 2:nMethods
        if any(active_k)
            vrf_vec(m) = mean((se_bps(active_k, 1) ./ se_bps(active_k, m)).^2);
        end
    end
    eff_speedup = vrf_vec .* (time_vec(1) ./ time_vec);

    MethodNames = string(configs(:, 1));
    summary = table(MethodNames, mse_vec, rmse_vec, mae_vec, max_vec, bias_vec, ...
                    mean_se, vrf_vec, cov_pct, time_vec, eff_speedup, ...
        'VariableNames', {'Method', 'MSE_FFT', 'RMSE_FFT', 'MAE_FFT', 'MaxErr_FFT', ...
                          'MeanBias', 'Mean_SE', 'Avg_VRF', 'CI95_Cov_Pct', 'Time_sec', 'Eff_Speedup'});

    mse          = mse_vec(4);   % MSE in bps^2 del metodo completo (AV + CV)
    rmse_mkt_bps = sqrt(mean((fft_price - mkt_price).^2)) * bps_scale;

    fprintf('\n=========================================================================================================\n');
    fprintf('  BATES (%s) MC vs FFT BENCHMARK [ALL ERRORS IN BPS OF F1=%.2f] | %s | %s | Strikes: %d | Nsim: %d | Fit RMSE: %.2f bps\n', ...
            upper(jump_model), market.F1, datestr(market.ValuationDate, 'yyyy-mm-dd'), upper(optionType), nK, Nsim, rmse_mkt_bps);
    fprintf('=========================================================================================================\n');
    disp(summary);

    % VRF strike-per-strike per il metodo completo (AV + CV)
    vrf_strike = (se_bps(:, 1) ./ max(se_bps(:, 4), 1e-12)).^2;
    vrf_strike(~active_k) = 1.0;

    results = table(K_vec, moneyness, mkt_price, fft_price, ...
                    mc_mat(:, 1), se_bps(:, 1), err_bps(:, 1), ...
                    mc_mat(:, 2), se_bps(:, 2), err_bps(:, 2), ...
                    mc_mat(:, 3), se_bps(:, 3), err_bps(:, 3), ...
                    mc_mat(:, 4), se_bps(:, 4), err_bps(:, 4), ...
                    vrf_strike, in_ci(:, 4), ...
        'VariableNames', {'K', 'K_over_F', 'MarketPrice', 'FFTPrice', ...
                          'MC_Std',  'SE_Std',  'Err_Std', ...
                          'MC_AV',   'SE_AV',   'Err_AV', ...
                          'MC_CV',   'SE_CV',   'Err_CV', ...
                          'MC_Both', 'SE_Both', 'Err_Both', ...
                          'VRF_Both', 'Both_In_CI'});

    %% 5. Plot diagnostici comparativi (errori e SE in bps)
    if doPlot
        figure('Name', sprintf('Bates (%s) VR Benchmark (%s - %s)', upper(jump_model), datestr(market.ValuationDate, 'yyyy-mm-dd'), optionType), ...
               'Color', 'w', 'Position', [90, 90, 1250, 760]);

        % --- Subplot 1: Prezzi Market / FFT / MC (AV+CV) in USD ---
        subplot(2, 2, 1);
        plot(K_vec, mkt_price,    'ko-',  'LineWidth', 1.1, 'MarkerSize', 4, 'DisplayName', 'Market Price'); hold on;
        plot(K_vec, fft_price,    'bs-',  'LineWidth', 1.3, 'MarkerSize', 5, 'DisplayName', 'Bates FFT (Exact)');
        plot(K_vec, mc_mat(:, 4), 'rx--', 'LineWidth', 1.2, 'MarkerSize', 5, 'DisplayName', 'Bates MC (AV + CV)');
        xline(market.F1, '--k', 'F_1 (ATM)', 'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
        grid on; legend('Location', 'best');
        ylabel('Option Price (USD)');
        title(sprintf('%s Chain (Bates-%s) — RMSE(AV+CV)=%.2f bps vs RMSE(Std)=%.2f bps', ...
              upper(optionType), upper(jump_model), rmse_vec(4), rmse_vec(1)));

        % --- Subplot 2: Errore MC - FFT in bps per i 4 metodi ---
        subplot(2, 2, 2);
        plot(K_vec, err_bps(:, 1), 'o-',  'Color', [0.65 0.65 0.65], 'LineWidth', 1.0, 'DisplayName', 'Standard'); hold on;
        plot(K_vec, err_bps(:, 2), 's--', 'Color', [0.20 0.50 0.85], 'LineWidth', 1.1, 'DisplayName', 'Antithetic');
        plot(K_vec, err_bps(:, 3), '^--', 'Color', [0.15 0.65 0.35], 'LineWidth', 1.1, 'DisplayName', 'Control Var');
        plot(K_vec, err_bps(:, 4), 'd-',  'Color', [0.85 0.20 0.20], 'LineWidth', 1.5, 'DisplayName', 'AV + CV');
        yline(0, 'k-', 'HandleVisibility', 'off');
        grid on; legend('Location', 'best');
        ylabel('MC - FFT Error (bps of F_1)');
        title('Discretization + Statistical Error vs Strike (bps)');

        % --- Subplot 3: Standard Error (SE) in bps lungo lo strike ---
        subplot(2, 2, 3);
        plot(K_vec, se_bps(:, 1), 'o-',  'Color', [0.65 0.65 0.65], 'LineWidth', 1.1, 'DisplayName', 'Standard SE'); hold on;
        plot(K_vec, se_bps(:, 2), 's--', 'Color', [0.20 0.50 0.85], 'LineWidth', 1.2, 'DisplayName', 'Antithetic SE');
        plot(K_vec, se_bps(:, 3), '^--', 'Color', [0.15 0.65 0.35], 'LineWidth', 1.2, 'DisplayName', 'Control Var SE');
        plot(K_vec, se_bps(:, 4), 'd-',  'Color', [0.85 0.20 0.20], 'LineWidth', 1.6, 'DisplayName', 'AV + CV SE');
        xline(market.F1, '--k', 'ATM', 'HandleVisibility', 'off');
        grid on; legend('Location', 'best');
        xlabel('Strike K'); ylabel('Standard Error (bps of F_1)');
        title('Standard Error Profile by Moneyness (bps)');

        % --- Subplot 4: Variance Reduction Factor (VRF) strike-per-strike ---
        subplot(2, 2, 4);
        vrf_av = (se_bps(:, 1) ./ max(se_bps(:, 2), 1e-12)).^2; vrf_av(~active_k) = 1;
        vrf_cv = (se_bps(:, 1) ./ max(se_bps(:, 3), 1e-12)).^2; vrf_cv(~active_k) = 1;
        plot(K_vec, vrf_av,     's--', 'Color', [0.20 0.50 0.85], 'LineWidth', 1.2, 'DisplayName', 'VRF: Antithetic'); hold on;
        plot(K_vec, vrf_cv,     '^--', 'Color', [0.15 0.65 0.35], 'LineWidth', 1.2, 'DisplayName', 'VRF: Control Var');
        plot(K_vec, vrf_strike, 'd-',  'Color', [0.85 0.20 0.20], 'LineWidth', 1.6, 'DisplayName', 'VRF: AV + CV');
        yline(1, 'k:', 'Baseline (1x)', 'HandleVisibility', 'off');
        xline(market.F1, '--k', 'ATM', 'HandleVisibility', 'off');
        grid on; legend('Location', 'best');
        xlabel('Strike K'); ylabel('Variance Reduction Factor (VRF)');
        title('Variance Reduction Factor across Moneyness');
    end
end