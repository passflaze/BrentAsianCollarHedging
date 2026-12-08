%% ========================================================================
%  4D HESTON ASIAN OPTION PRICER — END-TO-END VALIDATION SUITE
%  ========================================================================
%  This script executes the complete bottom-up verification pipeline for the
%  4D correlated Heston pricing framework prior to running the full backtest:
%    1. Environment & Market Dataset Initialization
%    2. Characteristic Function Check (Heston CF vs. Analytical GBM Limit)
%    3. FFT Pricing Engine Validation (FFT vs. Closed-Form Black-76)
%    4. Joint Calibration & 4D Monte Carlo Pathwise Diagnostics
%    5. MC vs. Exact FFT Cross-Validation & Variance Reduction Benchmark (bps)
%  ========================================================================

clearvars; close all; clc;
addpath(genpath('src'));

%% 1. Environment & Data Initialization
load(fullfile("data", "clean", "dataset_train.mat"), "dataset");
load(fullfile("data", "clean", "config.mat"), "config");

seed = 0;
rng(seed);

%% 2. Characteristic Function Limit Check (Heston CF vs. Analytical GBM CF)
% Verify that the Little Heston Trap characteristic function converges to the
% exact log-normal CF in the degenerate limit (theta -> 0, eta = sigma^2, rho = 0).
sigma_cf = 0.27;
TTM_cf   = 1.06;

m_test.heston = struct( ...
    'x0',     0, ...
    'sigma0', sigma_cf, ...
    'k',  2.0, ...
    'eta',    sigma_cf^2, ...
    'theta',  1e-4, ...
    'rho',    0, ...
    'ttm',    TTM_cf);

u_test     = linspace(-10, 10, 100) - 0.5i;
cf_hes     = HestonCF(m_test, u_test);
cf_gbm     = exp(-0.5 * sigma_cf^2 * TTM_cf * (u_test.^2 + 1i * u_test));
cf_max_err = max(abs(cf_hes - cf_gbm));

fprintf('=========================================================================\n');
fprintf('  STEP 1: CHARACTERISTIC FUNCTION LIMIT CHECK (HESTON vs. GBM)\n');
fprintf('=========================================================================\n');
fprintf('  Max |HestonCF - GBM_CF| along u - 0.5i : %.4e (Target < 1e-7)\n\n', cf_max_err);

%% 3. FFT Pricing Engine Validation (Log-Normal CF vs. Closed-Form Black-76)
% Verify numerical Fourier inversion accuracy across ITM, ATM, and deep OTM strikes.
sigma_fft   = 0.20;
TTM_fft     = 1.0;
strikes_fft = [10, 20, 30, 40, 50, 60];
F0_fft      = 20;

[fft_rmse, fft_errors] = FFTTestGBM(sigma_fft, TTM_fft, strikes_fft, F0_fft);

%% 4. Joint Calibration & 4D Monte Carlo Pathwise Diagnostics
% Calibrate the 4D Heston model on a representative pre-fixing date and inspect
% CIR variance paths, martingale preservation, cross-leg correlation, and runtime.
valuationDate = datetime(2020, 2, 1);
market        = getMarketData(dataset, valuationDate, config);

dynamics                  = "heston";
params_correlation.rho0   = 0.99;
params_correlation.lambda = 0.70;
params_correlation.minObs = 20;
params_correlation.maxObs = 60;

Kcall = 78;
type  = "Call";
Nsim  = 1e5;
debug = true;

rng(seed);
model = calibrateMarket(market, dataset, params_correlation, Kcall, [], dynamics);

% Run 4D daily Euler MC with Antithetic Variates (true) and Control Variate (true)
rng(seed);
[price, ci, se] = HestonMonteCarlo(market, model, dataset, Kcall, type, Nsim, debug, true, true);

%% 5. MC vs. Exact FFT Cross-Validation & Variance Reduction Benchmark (bps)
% Compare Standard MC, Antithetic Variates (AV), Control Variate (CV), and AV + CV
% against exact semi-analytical FFTEngine prices across all listed Leg 1 strikes.
[mse_call, results_call, summary_call] = ValidateMonteCarloHeston( ...
    market, model, dataset, Nsim, "Call", true, seed);

[mse_put, results_put, summary_put] = ValidateMonteCarloHeston( ...
    market, model, dataset, Nsim, "Put", true, seed);

%% 6. Final Validation Summary
fprintf('\n=========================================================================\n');
fprintf('  FINAL VALIDATION SUMMARY — ALL PIPELINE CHECKS COMPLETED\n');
fprintf('=========================================================================\n');
fprintf('  1. Heston CF vs. GBM Max Error       : %.4e\n', cf_max_err);
fprintf('  2. FFT Engine vs. Black-76 RMSE      : %.4e USD\n', fft_rmse);
fprintf('  3. Asian Call (K=%.0f, AV+CV) Price   : %.5f USD (SE = %.5f)\n', Kcall, price, se);
fprintf('  4. Leg 1 Call Chain RMSE (AV+CV)     : %.2f bps of F1\n', sqrt(mse_call));
fprintf('  5. Leg 1 Put  Chain RMSE (AV+CV)     : %.2f bps of F1\n', sqrt(mse_put));
fprintf('=========================================================================\n');