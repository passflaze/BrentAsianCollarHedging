%% ========================================================================
%  4D BATES (SVJ) ASIAN OPTION PRICER — VALIDATION SUITE
%  ========================================================================
%  This script executes the bottom-up verification pipeline for the Bates
%  (1996) stochastic volatility jump-diffusion model:
%    1. Environment & Market Dataset Initialization
%    2. Characteristic Function Limit Checks (Merton-JD & Kou-JD Analytical Limits)
%    3. Zero-Jump Reduction & Risk-Neutral Martingale Condition (u = 0, u = -1i)
%    4. Joint Bates Calibration & 4D SVJ Monte Carlo Pathwise Diagnostics
%    5. MC vs. Exact FFT Cross-Validation & Variance Reduction Benchmark (bps)
%    6. Final Validation Summary
%  ========================================================================

clearvars; close all; clc;
addpath(genpath('src'));

%% 1. Environment & Data Initialization
load(fullfile("data", "clean", "dataset_train.mat"), "dataset");
load(fullfile("data", "clean", "config.mat"), "config");

seed = 0;
rng(seed);

%% 2. Characteristic Function Limit Checks (Bates CF vs. Analytical JD Limits)
% Verify that BatesCF converges to the exact analytical jump-diffusion CFs
% in the degenerate Heston limit (theta -> 0, eta = sigma^2, rho = 0) for both
% Merton (Gaussian) and Kou (double-exponential) jump specifications.
sigma_cf = 0.27;
TTM_cf   = 1.06;
u_test   = linspace(-10, 10, 100) - 0.5i;

% Degenerate Heston diffusion substruct
heston_deg = struct( ...
    'x0',     0, ...
    'sigma0', sigma_cf, ...
    'k',      2.0, ...
    'eta',    sigma_cf^2, ...
    'theta',  1e-4, ...
    'rho',    0, ...
    'ttm',    TTM_cf);

% --- 2A. Bates-Merton vs. Analytical Merton Jump-Diffusion CF ---
lbd_m   = 1.8;
mu_m    = -0.08;
delta_m = 0.15;

m_merton.heston = heston_deg;
m_merton.bates  = struct( ...
    'jump_model', "merton", ...
    'ttm',        TTM_cf, ...
    'lambda',     lbd_m, ...
    'merton',     struct('mu', mu_m, 'delta', delta_m));

cf_bates_merton = BatesCF(m_merton, u_test);

beta_m       = lbd_m * (exp(mu_m + 0.5 * delta_m^2) - 1);
phi_m_exact  = exp(1i * u_test * mu_m - 0.5 * delta_m^2 * (u_test.^2));
cf_merton_jd = exp(-0.5 * sigma_cf^2 * TTM_cf * (u_test.^2 + 1i * u_test) + ...
                   lbd_m * TTM_cf * (phi_m_exact - 1) - 1i * u_test * beta_m * TTM_cf);

err_merton_cf = max(abs(cf_bates_merton - cf_merton_jd));

% --- 2B. Bates-Kou vs. Analytical Kou Jump-Diffusion CF ---
lbd_k       = 2.2;
p_k         = 0.35;
eta_plus_k  = 12.0;   % Must be > 1 for finite E[exp(Y)]
eta_minus_k = 8.0;    % Must be > 0

m_kou.heston = heston_deg;
m_kou.bates  = struct( ...
    'jump_model', "kou", ...
    'ttm',        TTM_cf, ...
    'lambda',     lbd_k, ...
    'kou',        struct('p', p_k, 'eta_plus', eta_plus_k, 'eta_minus', eta_minus_k));

cf_bates_kou = BatesCF(m_kou, u_test);

beta_k      = lbd_k * ((p_k * eta_plus_k) / (eta_plus_k - 1) + ...
                       ((1 - p_k) * eta_minus_k) / (eta_minus_k + 1) - 1);
phi_k_exact = (p_k * eta_plus_k) ./ (eta_plus_k - 1i * u_test) + ...
              ((1 - p_k) * eta_minus_k) ./ (eta_minus_k + 1i * u_test);
cf_kou_jd   = exp(-0.5 * sigma_cf^2 * TTM_cf * (u_test.^2 + 1i * u_test) + ...
                  lbd_k * TTM_cf * (phi_k_exact - 1) - 1i * u_test * beta_k * TTM_cf);

err_kou_cf = max(abs(cf_bates_kou - cf_kou_jd));

fprintf('=========================================================================\n');
fprintf('  STEP 1: CHARACTERISTIC FUNCTION LIMIT CHECKS (BATES vs. ANALYTICAL JD)\n');
fprintf('=========================================================================\n');
fprintf('  Max |BatesCF(Merton) - Merton_JD_CF| along u - 0.5i : %.4e (Target < 1e-7)\n', err_merton_cf);
fprintf('  Max |BatesCF(Kou)    - Kou_JD_CF|    along u - 0.5i : %.4e (Target < 1e-7)\n\n', err_kou_cf);

%% 3. Zero-Jump Reduction & Martingale Condition (Full Stochastic Vol + Jumps)
% Verify with non-degenerate Heston parameters that:
%   (a) lambda = 0 recovers HestonCF exactly;
%   (b) BatesCF(0) == 1 (normalization) and BatesCF(-1i) == 1 (martingale).
m_full.heston = struct( ...
    'x0',     0, ...
    'sigma0', 0.28, ...
    'k',      2.5, ...
    'eta',    0.09, ...
    'theta',  0.55, ...
    'rho',    -0.65, ...
    'ttm',    TTM_cf);

% (a) Zero-jump limit (lambda = 0)
m_zero       = m_full;
m_zero.bates = struct('jump_model', "merton", 'ttm', TTM_cf, 'lambda', 0, ...
                      'merton', struct('mu', mu_m, 'delta', delta_m));
err_zero_jump = max(abs(BatesCF(m_zero, u_test) - HestonCF(m_full, u_test)));

% (b) Full stochastic volatility + Merton jumps
m_full_m       = m_full;
m_full_m.bates = m_merton.bates;
norm_err_m     = abs(BatesCF(m_full_m, 0) - 1);
mtg_err_m      = abs(BatesCF(m_full_m, -1i) - 1);

% (c) Full stochastic volatility + Kou jumps
m_full_k       = m_full;
m_full_k.bates = m_kou.bates;
norm_err_k     = abs(BatesCF(m_full_k, 0) - 1);
mtg_err_k      = abs(BatesCF(m_full_k, -1i) - 1);

fprintf('=========================================================================\n');
fprintf('  STEP 2: ZERO-JUMP REDUCTION & MARTINGALE CHECKS (NON-DEGENERATE SVJ)\n');
fprintf('=========================================================================\n');
fprintf('  Max |BatesCF(lambda=0) - HestonCF|                  : %.4e (Target < 1e-14)\n', err_zero_jump);
fprintf('  Merton SVJ |CF(0) - 1| = %.4e | |CF(-1i) - 1| = %.4e (Target < 1e-14)\n', norm_err_m, mtg_err_m);
fprintf('  Kou    SVJ |CF(0) - 1| = %.4e | |CF(-1i) - 1| = %.4e (Target < 1e-14)\n\n', norm_err_k, mtg_err_k);

%% 4. Joint Calibration & 4D Bates Monte Carlo Pathwise Diagnostics
% Calibrate the 4D Bates (SVJ) model on a representative pre-fixing date and
% inspect CIR variance paths, synchronous co-jumps, martingale preservation,
% cross-leg correlation, and simulation runtime.
valuationDate = datetime(2020, 2, 1);
market        = getMarketData(dataset, valuationDate, config);

dynamics                  = "batesmerton";
params_correlation.rho0   = 0.99;
params_correlation.lambda = 0.70;
params_correlation.minObs = 20;
params_correlation.maxObs = 60;

Kcall        = 78;
type         = "Call";
Nsim         = 1e5;
debug        = true;
lambda_bates = 3.0;

rng(seed);
model = calibrateMarket(market, dataset, params_correlation, Kcall, [], dynamics, [], lambda_bates);

rng(seed);
[price, ci, se] = BatesMonteCarlo(market, model, dataset, Kcall, type, Nsim, debug, true, true);

%% 5. MC vs. Exact FFT Cross-Validation & Variance Reduction Benchmark (bps)
% Compare Standard MC, Antithetic Variates (AV), Control Variate (CV), and AV + CV
% against exact semi-analytical FFTEngine prices across all listed Leg 1 strikes.
[mse_call, results_call, summary_call] = ValidateMonteCarloBates( ...
    market, model, dataset, Nsim, "Call", true, seed);

[mse_put, results_put, summary_put] = ValidateMonteCarloBates( ...
    market, model, dataset, Nsim, "Put", true, seed);

%% 6. Final Validation Summary
fprintf('\n=========================================================================\n');
fprintf('  FINAL BATES VALIDATION SUMMARY — ALL PIPELINE CHECKS COMPLETED\n');
fprintf('=========================================================================\n');
fprintf('  1. Bates CF vs. Merton-JD Max Error   : %.4e\n', err_merton_cf);
fprintf('  2. Bates CF vs. Kou-JD Max Error      : %.4e\n', err_kou_cf);
fprintf('  3. Zero-Jump vs. Heston CF Max Error  : %.4e\n', err_zero_jump);
fprintf('  4. Martingale |CF(-1i) - 1|           : %.4e (Merton) | %.4e (Kou)\n', mtg_err_m, mtg_err_k);
fprintf('  5. Asian Call (K=%.0f, AV+CV) Price    : %.5f USD (SE = %.5f)\n', Kcall, price, se);
fprintf('  6. Leg 1 Call Chain RMSE (AV+CV)      : %.2f bps of F1\n', sqrt(mse_call));
fprintf('  7. Leg 1 Put  Chain RMSE (AV+CV)      : %.2f bps of F1\n', sqrt(mse_put));
fprintf('=========================================================================\n');