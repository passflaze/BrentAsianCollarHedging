function [Vega1, Vega2, Vega_par] = ComputeVega_Asian(m_up1, m_dn1, m_up2, m_dn2, market, dataset, Kput, Kcall, method, dynamics, Nsim, seed, d_vol)
% COMPUTEVEGA_ASIAN Computes partial Vegas (Vega1 w.r.t. leg 1 smile, Vega2 w.r.t. leg 2 smile)
% and parallel Vega for the Asian Collar: Call(Kcall) - Put(Kput),
% using pre-shifted and pre-calibrated model structs passed in input.
%
% Inputs:
%   m_up1    - Upward-shifted model struct on leg 1 smile
%   m_dn1    - Downward-shifted model struct on leg 1 smile
%   m_up2    - Upward-shifted model struct on leg 2 smile
%   m_dn2    - Downward-shifted model struct on leg 2 smile
%   market   - Struct containing current market data (F1, F2, ValuationDate, nRealized, realizedFixings)
%   dataset  - Struct containing market tables, SOFR curve, and fixing calendar
%   Kput     - Strike price of the Put option (scalar)
%   Kcall    - Strike price of the Call option (scalar)
%   method   - Pricing method: "MomentMatching" or "MonteCarlo" (default: "MomentMatching")
%   dynamics - Futures dynamics: "gbm" or "heston" (default: "gbm")
%   Nsim     - Number of Monte Carlo paths (optional for MomentMatching)
%   seed     - Fixed RNG seed for Common Random Numbers in Monte Carlo (default: 42)
%   d_vol    - Implied volatility shift amplitude used to build the shifted models (default: 0.01)
%
% Outputs:
%   Vega1    - Partial Vega w.r.t. a shift on leg 1 implied volatility smile (per barrel)
%   Vega2    - Partial Vega w.r.t. a shift on leg 2 implied volatility smile (per barrel)
%   Vega_par - Parallel Vega w.r.t. a simultaneous shift on both legs (Vega1 + Vega2)

    if nargin < 9  || isempty(method),   method   = "MomentMatching"; end
    if nargin < 10 || isempty(dynamics), dynamics = "gbm";            end
    if nargin < 11,                      Nsim     = [];               end
    if nargin < 12 || isempty(seed),     seed     = 42;               end
    if nargin < 13 || isempty(d_vol),    d_vol    = 0.01;             end

    % Helper function to evaluate the collar (Call - Put) for a given model struct
    evalCollar = @(mdl) ...
        priceAsianOption(mdl, market, dataset, Kcall, 'Call', method, dynamics, Nsim, seed) - ...
        priceAsianOption(mdl, market, dataset, Kput,  'Put',  method, dynamics, Nsim, seed);

    Vega1 = (evalCollar(m_up1) - evalCollar(m_dn1)) / (2 * d_vol);
    Vega2 = (evalCollar(m_up2) - evalCollar(m_dn2)) / (2 * d_vol);

    % --- 3. PARALLEL VEGA ---
    Vega_par = Vega1 + Vega2;
end

