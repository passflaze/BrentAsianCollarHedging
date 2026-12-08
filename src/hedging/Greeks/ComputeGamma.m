function [Gamma11, Gamma22, Gamma12, Gamma_par] = ComputeGamma(model, market, dataset, Kput, Kcall, method, dynamics, Nsim, seed)
% COMPUTEGAMMA Computes the 2x2 Gamma Hessian matrix (Gamma11, Gamma22, Gamma12)
% and parallel Gamma for the Market Maker's collar: +1 Put(Kput) - 1 Call(Kcall).
%
% Inputs:
%   model     - Struct containing calibrated model parameters (rho, smiles / implied vols)
%   market    - Struct containing current market data (F1, F2, ValuationDate, etc.)
%   dataset   - Struct containing market tables, SOFR curve, and fixing calendar
%   Kput      - Strike price of the long Put option (scalar)
%   Kcall     - Strike price of the short Call option (scalar)
%   method    - Pricing method: "MomentMatching" or "MonteCarlo" (default: "momentmatching")
%   dynamics  - Futures dynamics: "GBM" or "Heston" (default: "gbm")
%   Nsim      - Number of Monte Carlo simulation paths (optional for MomentMatching)
%   seed      - Fixed RNG seed for Common Random Numbers in Monte Carlo (default: 42)
%
% Outputs (per barrel; multiply by notional 1e6 for total exposure):
%   Gamma11   - Pure second-order partial derivative d^2 V_MM / dF1^2 (holding F2 fixed)
%   Gamma22   - Pure second-order partial derivative d^2 V_MM / dF2^2 (holding F1 fixed)
%   Gamma12   - Cross-Gamma second-order partial derivative d^2 V_MM / (dF1 dF2)
%   Gamma_par - Parallel-shift Gamma = Gamma11 + Gamma22 + 2*Gamma12

    if nargin < 6 || isempty(method),   method   = "momentmatching"; end
    if nargin < 7 || isempty(dynamics), dynamics = "gbm"; end
    if nargin < 8,                      Nsim     = []; end
    if nargin < 9 || isempty(seed),     seed     = 42; end

    % Extract current futures prices
    F1 = market.F1;
    F2 = market.F2;

    % Relative bump sizes (0.5% for Moment Matching; 1%-1.5% recommended for Monte Carlo)
    eps1 = 0.005 * F1;
    eps2 = 0.005 * F2;

    % Helper function to evaluate the Market Maker's collar (+Put -Call) for a given market struct
    evalCollarMM = @(mkt) ...
        priceAsianOption(model, mkt, dataset, Kput,  'Put',  method, dynamics, Nsim, seed) - ...
        priceAsianOption(model, mkt, dataset, Kcall, 'Call', method, dynamics, Nsim, seed);

    % Base collar value at current market prices
    V0 = evalCollarMM(market);

    % --- 1. PURE GAMMA 11 (second-order central difference w.r.t. F1, F2 fixed) ---
    m_u1 = market; m_u1.F1 = F1 + eps1;
    m_d1 = market; m_d1.F1 = F1 - eps1;
    Gamma11 = (evalCollarMM(m_u1) - 2*V0 + evalCollarMM(m_d1)) / (eps1^2);

    % --- 2. PURE GAMMA 22 (second-order central difference w.r.t. F2, F1 fixed) ---
    m_u2 = market; m_u2.F2 = F2 + eps2;
    m_d2 = market; m_d2.F2 = F2 - eps2;
    Gamma22 = (evalCollarMM(m_u2) - 2*V0 + evalCollarMM(m_d2)) / (eps2^2);

    % --- 3. CROSS-GAMMA 12 (mixed partial derivative using 4 corner bumps) ---
    m_uu = market; m_uu.F1 = F1 + eps1; m_uu.F2 = F2 + eps2;
    m_ud = market; m_ud.F1 = F1 + eps1; m_ud.F2 = F2 - eps2;
    m_du = market; m_du.F1 = F1 - eps1; m_du.F2 = F2 + eps2;
    m_dd = market; m_dd.F1 = F1 - eps1; m_dd.F2 = F2 - eps2;
    Gamma12 = (evalCollarMM(m_uu) - evalCollarMM(m_ud) - evalCollarMM(m_du) + evalCollarMM(m_dd)) / (4 * eps1 * eps2);

    % --- 4. TOTAL PARALLEL GAMMA (simultaneous parallel shift dF1 = dF2 = dF) ---
    Gamma_par = Gamma11 + Gamma22 + 2 * Gamma12;
end