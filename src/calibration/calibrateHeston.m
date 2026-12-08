function heston = calibrateHeston(valuation_date, market, model, leg, prev_model, debug)
% CALIBRATEHESTON Calibrates Heston parameters on a single underlying leg (leg = 1 or 2),
% assuming x0 = 0, sigma0 = sigma_ATM, and futures-style margined options (r = 0).
%
% Inputs:
%   valuation_date - Valuation date (datetime)
%   market         - Struct containing .F1, .F2, .OptionsLeg1, .OptionsLeg2
%   model          - Current model struct (with .smile_leg1 / .smile_leg2 already computed)
%   leg            - Underlying leg index to calibrate (1 or 2)
%   prev_model     - (optional) Previous model struct used for warm-start initialization
%   debug          - (optional) Boolean; if true, prints calibrated parameters and fit errors
%
% Output:
%   heston         - Substruct containing calibrated parameters and fit diagnostics for the leg

    if nargin < 5
        prev_model = [];
    end
    if nargin < 6 || isempty(debug)
        debug = false;
    end

    %% 1. Extract smile, futures price, and option chain for the selected leg
    if leg == 1
        smile        = model.smile_leg1;
        F            = market.F1;
        optionsTable = market.OptionsLeg1;
    elseif leg == 2
        smile        = model.smile_leg2;
        F            = market.F2;
        optionsTable = market.OptionsLeg2;
    else
        error('calibrateHeston:InvalidLeg', 'leg must be 1 or 2.');
    end

    sigma0 = pchip(smile.K, smile.IV, F);
    x0     = 0;

    %% 2. Compute target Call prices from the input smile via Black-76 (r = 0)
    tau   = days(optionsTable.expiration(1) - valuation_date) / 365;
    K     = smile.K(:);
    C_mkt = arrayfun(@(k, sig) BlackPrice(F, k, tau, sig, 'Call'), K, smile.IV(:));

    %% 3. Optimize parameters x = [k, theta, eta, rho]
    lb = [0.05, 1e-3, 1e-4, -0.99];
    ub = [15.0, 5.0,  4.0,   0.99];

    if ~isempty(prev_model) && isfield(prev_model, 'heston') && ...
       numel(prev_model.heston.theta) >= leg && isfinite(prev_model.heston.theta(leg))
        x_init = [prev_model.heston.k(min(leg, numel(prev_model.heston.k))), ...
                  prev_model.heston.theta(leg), ...
                  prev_model.heston.eta(leg), ...
                  prev_model.heston.rho(leg)];
        x_init = min(max(x_init, lb + 1e-5), ub - 1e-5);
    else
        x_init = [2.0, 0.8, sigma0^2, -0.3];
    end

    opts = optimoptions('lsqnonlin', 'Display', 'off', ...
                        'FunctionTolerance', 1e-6, 'StepTolerance', 1e-6);

    objFun = @(x) hestonResiduals(x, K, C_mkt, F, tau, x0, sigma0);

    [x_opt, ~, res_opt, exitflag] = lsqnonlin(objFun, x_init, lb, ub, opts);

    %% 4. Build Heston substructure for the single leg
    heston = struct( ...
        'x0',         x0, ...
        'sigma0',     sigma0, ...
        'k',          x_opt(1), ...
        'theta',      x_opt(2), ...
        'eta',        x_opt(3), ...
        'rho',        x_opt(4), ...
        'ttm',        tau, ...
        'calib_rmse', sqrt(mean(res_opt.^2)), ...
        'exitflag',   exitflag);

    %% 5. Print calibration diagnostics if debug == true
    if debug
        C_mod  = C_mkt + res_opt;
        feller = 2 * x_opt(1) * x_opt(3) / (x_opt(2)^2);

        fprintf('\n================================================================================\n');
        fprintf('  HESTON CALIBRATION DEBUG (LEG %d) | Date: %s | exitflag = %d\n', ...
                leg, datestr(valuation_date, 'yyyy-mm-dd'), exitflag);
        fprintf('================================================================================\n');
        fprintf('  F0 (Future)           : %.4f\n', F);
        fprintf('  TTM (years)           : %.4f\n', tau);
        fprintf('  sigma0 (ATM vol)      : %.4f\n', sigma0);
        fprintf('  k (mean-reversion)    : %.4f\n', x_opt(1));
        fprintf('  eta (long-run var)    : %.4f\n', x_opt(3));
        fprintf('  theta (vol-of-vol)    : %.4f\n', x_opt(2));
        fprintf('  rho (corr)            : %.4f\n', x_opt(4));
        fprintf('  Feller (2k*eta/th^2)  : %.4f\n', feller);
        fprintf('  RMSE : %.5f USD | MAE : %.5f USD | Max Abs Err : %.5f USD (n = %d)\n', ...
                heston.calib_rmse, mean(abs(res_opt)), max(abs(res_opt)), numel(K));
        fprintf('================================================================================\n');

        printLegErrors(sprintf('LEG %d', leg), K, F, C_mkt, C_mod, res_opt);
        fprintf('\n');
    end
end

%% ========================================================================
%  LOCAL HELPER FUNCTIONS
%  ========================================================================

function printLegErrors(label, K, F, C_mkt, C_mod, err)
    fprintf('\n  [%s] Strike-by-Strike Fit (F0 = %.2f):\n', label, F);
    fprintf('  %-8s | %-8s | %-11s | %-11s | %-11s\n', ...
            'Strike', 'K / F0', 'Mkt Call', 'Heston Call', 'Error');
    fprintf('  ------------------------------------------------------------\n');
    for i = 1:numel(K)
        fprintf('  %-8.2f | %-8.3f | %-11.5f | %-11.5f | %+11.5f\n', ...
                K(i), K(i)/F, C_mkt(i), C_mod(i), err(i));
    end
end

function res = hestonResiduals(x, K, C_mkt, F, tau, x0, sigma0)
    delta_x = [];
    delta_z = 0.0025;
    M       = 14;

    m.heston = struct('x0', x0, 'sigma0', sigma0, 'k', x(1), ...
                      'theta', x(2), 'eta', x(3), 'rho', x(4), 'ttm', tau);

    [~, C_model] = FFTEngine(@(u) HestonCF(m, u), delta_x, delta_z, M, K, F);

    res = C_model(:) - C_mkt(:);
end