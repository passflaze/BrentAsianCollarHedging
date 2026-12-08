function [bates, heston] = calibrateBates(valuation_date, market, model, leg, jump_model, prev_model, debug)
% CALIBRATEBATES Calibrates Bates stochastic volatility jump-diffusion
% parameters on a single underlying leg (leg = 1 or 2), assuming x0 = 0,
% sigma0 = sigma_ATM, fixed jump intensity lambda, and futures-style margined
% options (r = 0). Supports both "merton" and "kou" jump specifications.
%
% Inputs:
%   valuation_date - Valuation date (datetime)
%   market         - Struct containing .F1, .F2, .OptionsLeg1, .OptionsLeg2
%   model          - Current model struct (with .smile_leg1 / .smile_leg2 already computed,
%                    and optional .bates.lambda for fixed jump intensity)
%   leg            - Underlying leg index to calibrate (1 or 2)
%   jump_model     - String/char specifying jump distribution: "merton" or "kou"
%   prev_model     - (optional) Previous model struct used for warm-start initialization
%   debug          - (optional) Boolean; if true, prints calibrated parameters and fit errors
%
% Outputs:
%   bates          - Substruct containing calibrated jump parameters (.merton or .kou),
%                    .lambda, .ttm, .jump_model, and fit diagnostics for the leg
%   heston         - Substruct containing calibrated diffusion parameters and fit diagnostics

    if nargin < 5 || isempty(jump_model)
        jump_model = "merton";
    end
    if nargin < 6
        prev_model = [];
    end
    if nargin < 7 || isempty(debug)
        debug = false;
    end

    jump_model = lower(strtrim(string(jump_model)));
    if ~(jump_model == "merton" || jump_model == "kou")
        error('calibrateBates:InvalidJumpModel', ...
              'jump_model must be "merton" or "kou". Received: "%s".', jump_model);
    end

    %% 1. Extract smile, futures price, option chain, and fixed jump intensity
    if leg == 1
        smile        = model.smile_leg1;
        F            = market.F1;
        optionsTable = market.OptionsLeg1;
    elseif leg == 2
        smile        = model.smile_leg2;
        F            = market.F2;
        optionsTable = market.OptionsLeg2;
    else
        error('calibrateBates:InvalidLeg', 'leg must be 1 or 2.');
    end

    sigma0 = pchip(smile.K, smile.IV, F);
    x0     = 0;

    if isfield(model, 'bates') && isfield(model.bates, 'lambda') && ~isempty(model.bates.lambda)
        lambda = model.bates.lambda(min(leg, numel(model.bates.lambda)));
    elseif ~isempty(prev_model) && isfield(prev_model, 'bates') && ...
           isfield(prev_model.bates, 'lambda') && ~isempty(prev_model.bates.lambda)
        lambda = prev_model.bates.lambda(min(leg, numel(prev_model.bates.lambda)));
    else
        lambda = 2.0; % Default fixed Poisson intensity (jumps/year)
    end

    %% 2. Compute target Call prices from the input smile via Black-76 (r = 0)
    tau   = days(optionsTable.expiration(1) - valuation_date) / 365;
    K     = smile.K(:);
    C_mkt = arrayfun(@(k, sig) BlackPrice(F, k, tau, sig, 'Call'), K, smile.IV(:));

    %% 3. Configure parameter bounds and warm-start / cold-start initialization
    % Diffusion parameters: [k, theta, eta, rho]
    lb_diff   = [0.05, 1e-3, 1e-4, -0.99];
    ub_diff   = [15.0, 2.50, 1.50,  0.99];

    hasPrevHeston = ~isempty(prev_model) && isfield(prev_model, 'heston') && ...
                    numel(prev_model.heston.theta) >= leg && isfinite(prev_model.heston.theta(leg));

    if hasPrevHeston
        init_diff = [prev_model.heston.k(leg), ...
                     prev_model.heston.theta(leg), ...
                     prev_model.heston.eta(leg), ...
                     prev_model.heston.rho(leg)];
    else
        init_diff = [2.0, 0.6, sigma0^2, -0.25];
    end

    if jump_model == "merton"
        % Jump parameters: [mu, delta]
        lb_jump = [-1.0, 1e-3];
        ub_jump = [ 1.0, 1.50];

        hasPrevJump = ~isempty(prev_model) && isfield(prev_model, 'bates') && ...
                      isfield(prev_model.bates, 'merton') && ~isempty(prev_model.bates.merton);
        if hasPrevJump
            pm = prev_model.bates.merton;
            init_jump = [pm.mu(leg), ...
                         pm.delta(leg)];
        else
            init_jump = [-0.05, 0.15];
        end
    else
        % Jump parameters: [p, eta_plus, eta_minus] (eta_plus > 1 for finite E[exp(Y)])
        lb_jump = [0.01, 1.05, 0.50];
        ub_jump = [0.99, 50.0, 50.0];

        hasPrevJump = ~isempty(prev_model) && isfield(prev_model, 'bates') && ...
                      isfield(prev_model.bates, 'kou') && ~isempty(prev_model.bates.kou);
        if hasPrevJump
            pk = prev_model.bates.kou;
            init_jump = [pk.p(leg), ...
                         pk.eta_plus(leg), ...
                         pk.eta_minus(leg)];
        else
            init_jump = [0.40, 12.0, 10.0];
        end
    end

    lb     = [lb_diff, lb_jump];
    ub     = [ub_diff, ub_jump];
    x_init = min(max([init_diff, init_jump], lb + 1e-5), ub - 1e-5);

    %% 4. Optimize joint Bates parameters via non-linear least squares
    opts = optimoptions('lsqnonlin', 'Display', 'off', ...
                        'FunctionTolerance', 1e-6, 'StepTolerance', 1e-6);

    objFun = @(x) batesResiduals(x, K, C_mkt, F, tau, x0, sigma0, lambda, jump_model);

    [x_opt, ~, res_opt, exitflag] = lsqnonlin(objFun, x_init, lb, ub, opts);

    rmse = sqrt(mean(res_opt.^2));

    %% 5. Build Heston and Bates substructures for the single leg
    heston = struct( ...
        'x0',         x0, ...
        'sigma0',     sigma0, ...
        'k',          x_opt(1), ...
        'theta',      x_opt(2), ...
        'eta',        x_opt(3), ...
        'rho',        x_opt(4), ...
        'ttm',        tau, ...
        'calib_rmse', rmse, ...
        'exitflag',   exitflag);

    bates = struct( ...
        'ttm',        tau, ...
        'lambda',     lambda, ...
        'jump_model', jump_model, ...
        'calib_rmse', rmse, ...
        'exitflag',   exitflag);

    if jump_model == "merton"
        bates.merton = struct('mu', x_opt(5), 'delta', x_opt(6));
        bates.beta   = lambda * (exp(x_opt(5) + 0.5 * x_opt(6)^2) - 1);
    else
        bates.kou  = struct('p', x_opt(5), 'eta_plus', x_opt(6), 'eta_minus', x_opt(7));
        bates.beta = lambda * ((x_opt(5) * x_opt(6)) / (x_opt(6) - 1) + ...
                               ((1 - x_opt(5)) * x_opt(7)) / (x_opt(7) + 1) - 1);
    end

    %% 6. Print calibration diagnostics if debug == true
    if debug
        C_mod  = C_mkt + res_opt;
        feller = 2 * x_opt(1) * x_opt(3) / (x_opt(2)^2);

        fprintf('\n================================================================================\n');
        fprintf('  BATES CALIBRATION DEBUG (LEG %d | %s) | Date: %s | exitflag = %d\n', ...
                leg, upper(jump_model), datestr(valuation_date, 'yyyy-mm-dd'), exitflag);
        fprintf('================================================================================\n');
        fprintf('  F0 (Future)           : %.4f\n', F);
        fprintf('  TTM (years)           : %.4f\n', tau);
        fprintf('  sigma0 (ATM vol)      : %.4f\n', sigma0);
        fprintf('  k (mean-reversion)    : %.4f\n', x_opt(1));
        fprintf('  eta (long-run var)    : %.4f\n', x_opt(3));
        fprintf('  theta (vol-of-vol)    : %.4f\n', x_opt(2));
        fprintf('  rho (corr)            : %.4f\n', x_opt(4));
        fprintf('  Feller (2k*eta/th^2)  : %.4f\n', feller);
        fprintf('  lambda (jumps/yr)     : %.4f (fixed)\n', lambda);

        if jump_model == "merton"
            beta = lambda * (exp(x_opt(5) + 0.5 * x_opt(6)^2) - 1);
            fprintf('  mu (jump mean)        : %+.4f\n', x_opt(5));
            fprintf('  delta (jump std)      : %.4f\n', x_opt(6));
        else
            beta = lambda * ((x_opt(5) * x_opt(6)) / (x_opt(6) - 1) + ...
                             ((1 - x_opt(5)) * x_opt(7)) / (x_opt(7) + 1) - 1);
            fprintf('  p (up-jump prob)      : %.4f\n', x_opt(5));
            fprintf('  eta_plus (up rate)    : %.4f\n', x_opt(6));
            fprintf('  eta_minus (down rate) : %.4f\n', x_opt(7));
        end

        fprintf('  beta (mtg comp.)      : %+.4f\n', beta);
        fprintf('  RMSE : %.5f USD | MAE : %.5f USD | Max Abs Err : %.5f USD (n = %d)\n', ...
                rmse, mean(abs(res_opt)), max(abs(res_opt)), numel(K));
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
            'Strike', 'K / F0', 'Mkt Call', 'Bates Call', 'Error');
    fprintf('  ------------------------------------------------------------\n');
    for i = 1:numel(K)
        fprintf('  %-8.2f | %-8.3f | %-11.5f | %-11.5f | %+11.5f\n', ...
                K(i), K(i)/F, C_mkt(i), C_mod(i), err(i));
    end
end

function res = batesResiduals(x, K, C_mkt, F, tau, x0, sigma0, lambda, jump_model)
    delta_x = [];
    delta_z = 0.0025;
    M       = 14;

    m.heston = struct('x0', x0, 'sigma0', sigma0, 'k', x(1), ...
                      'theta', x(2), 'eta', x(3), 'rho', x(4), 'ttm', tau);

    m.bates = struct('jump_model', jump_model, 'ttm', tau, 'lambda', lambda);
    if jump_model == "merton"
        m.bates.merton = struct('mu', x(5), 'delta', x(6));
    else
        m.bates.kou = struct('p', x(5), 'eta_plus', x(6), 'eta_minus', x(7));
    end

    [~, C_model] = FFTEngine(@(u) BatesCF(m, u), delta_x, delta_z, M, K, F);

    res = C_model(:) - C_mkt(:);
end