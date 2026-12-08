function [Delta1, Delta2] = ComputeDelta_EU(option, model, market, dataset, method, dynamics, Nsim, seed)
% COMPUTEDELTA_EU Computes the partial Deltas (Delta1 w.r.t. F1, Delta2 w.r.t. F2)
% of a single European option (per barrel), supporting:
%   - GBM + "analytic" (Black-76 closed form with smile-interpolated volatility)
%   - Heston + "fft" (Lewis FFT via FFTEngine & HestonCF, central finite differences)
%   - Bates ("batesmerton" / "bateskou") + "fft" (Lewis FFT via FFTEngine & BatesCF,
%     central finite differences)
%   - General fallback ("MomentMatching" / "MonteCarlo" across all dynamics) via
%     single-fixing numerical central finite differences
%
% Inputs:
%   option   - Struct or 1-row table with fields .option_ticker and .option_type
%   model    - Struct containing calibrated model parameters (smiles, heston, bates, etc.)
%   market   - Struct containing current market snapshot (ValuationDate, F1, F2,
%              OptionsLeg1, OptionsLeg2, SofrRate, ...)
%   dataset  - Struct containing market tables, SOFR curve, and fixing calendar
%   method   - (Optional) Pricing method: "analytic", "fft", "MomentMatching", or
%              "MonteCarlo" (default: "montecarlo")
%   dynamics - (Optional) Futures dynamics: "gbm" (default), "heston",
%              "batesmerton", or "bateskou"
%   Nsim     - (Optional) Number of Monte Carlo simulation paths (default: 1e5)
%   seed     - (Optional) Fixed RNG seed for Common Random Numbers (default: 42)
%
% Outputs:
%   Delta1   - Partial derivative of the European option w.r.t. F1 (0 if written on F2)
%   Delta2   - Partial derivative of the European option w.r.t. F2 (0 if written on F1)

    if nargin < 5 || isempty(method),   method   = "montecarlo"; end
    if nargin < 6 || isempty(dynamics), dynamics = "gbm";        end
    if nargin < 7 || isempty(Nsim),     Nsim     = 1e5;          end
    if nargin < 8 || isempty(seed),     seed     = 42;           end

    ticker = string(option.option_ticker);
    otype  = string(option.option_type);


    %% 1. Identify Underlying Leg (F1 vs. F2) and Extract Contract Specs
    idx1 = [];
    if isfield(market, 'OptionsLeg1') && ~isempty(market.OptionsLeg1)
        idx1 = find(strcmpi(string(market.OptionsLeg1.option_ticker), ticker) & ...
                    strcmpi(string(market.OptionsLeg1.option_type),   otype), 1);
    end

    if ~isempty(idx1)
        legIndex = 1;
        opt_row  = market.OptionsLeg1(idx1, :);
        F        = market.F1;
    else
        idx2 = [];
        if isfield(market, 'OptionsLeg2') && ~isempty(market.OptionsLeg2)
            idx2 = find(strcmpi(string(market.OptionsLeg2.option_ticker), ticker) & ...
                        strcmpi(string(market.OptionsLeg2.option_type),   otype), 1);
        end

        if ~isempty(idx2)
            legIndex = 2;
            opt_row  = market.OptionsLeg2(idx2, :);
            F        = market.F2;
        else
            error('ComputeDelta_EU:OptionNotFound', ...
                  'Option "%s" (%s) not found in market.OptionsLeg1 or market.OptionsLeg2.', ...
                  ticker, otype);
        end
    end

    K     = opt_row.strike;
    T_opt = opt_row.expiration;

    % Edge case: option expiring on or before ValuationDate
    if T_opt <= market.ValuationDate
        if strcmpi(otype, 'Call')
            delta_val = double(F > K);
        else
            delta_val = -double(F < K);
        end
        Delta1 = delta_val * (legIndex == 1);
        Delta2 = delta_val * (legIndex == 2);
        return;
    end

    %% 2. Common Time-to-Maturity, Discount Factor & Bump Size
    TTM = double(opt_row.time_to_expiry_days) / 365;
    if isfield(market, 'SofrRate') && ~isempty(market.SofrRate)
        DF = getDiscountFactor(dataset.sofr, market.ValuationDate, T_opt);
    else
        DF = 1.0;
    end

    eps = 0.005 * F;

    %% 3. Compute Delta by Pricing Method and Dynamics
    if strcmpi(method, "analytic") && strcmpi(dynamics, "gbm")
        % --- Analytical Black-76 Formula ---
        dataset_eu = dataset;
        dataset_eu.fixingCalendar = table(T_opt, legIndex, 'VariableNames', {'fixingDate', 'legIndex'});

        [~, sigma, ~] = fitSmile(model.smile_leg1, model.smile_leg2, market, dataset_eu, K);

        if ~isempty(idx1)
            sigma = sigma(1);
        else
            sigma = sigma(2);
        end

        d1 = (log(F / K) + 0.5 * sigma^2 * TTM) / (sigma * sqrt(TTM));
        if strcmpi(otype, 'Call')
            delta_val = DF * normcdf(d1);
        else
            delta_val = DF * (normcdf(d1) - 1);
        end

    elseif strcmpi(method, "fft") && strcmpi(dynamics, "heston")
        % --- Semi-Analytical Heston FFT (Lewis Formula) ---
        m_leg = struct();
        m_leg.heston = struct( ...
            'x0',     0, ...
            'sigma0', model.heston.sigma0(legIndex), ...
            'k',      model.heston.k(min(legIndex, numel(model.heston.k))), ...
            'eta',    model.heston.eta(legIndex), ...
            'theta',  model.heston.theta(legIndex), ...
            'rho',    model.heston.rho(legIndex), ...
            'ttm',    TTM);

        cf_handle = @(u) HestonCF(m_leg, u);

        M       = 14;
        delta_z = 0.025;
        delta_x = [];

        F_up = F + eps;
        F_dn = F - eps;

        [~, call_undisc_up] = FFTEngine(cf_handle, delta_x, delta_z, M, K, F_up);
        [~, call_undisc_dn] = FFTEngine(cf_handle, delta_x, delta_z, M, K, F_dn);

        if strcmpi(otype, 'Call')
            price_up   = DF * call_undisc_up;
            price_down = DF * call_undisc_dn;
        else
            price_up   = DF * (call_undisc_up - (F_up - K));
            price_down = DF * (call_undisc_dn - (F_dn - K));
        end

        delta_val = (price_up - price_down) / (2 * eps);

    elseif strcmpi(method, "fft") && (strcmpi(dynamics, "batesmerton") || strcmpi(dynamics, "bateskou"))
        % --- Semi-Analytical Bates SVJ FFT (Lewis Formula) ---
        if isfield(model.bates, 'jump_model') && ~isempty(model.bates.jump_model)
            jm = lower(strtrim(string(model.bates.jump_model)));
        else
            jm = erase(lower(strtrim(string(dynamics))), "bates");
        end

        m_leg = struct();
        m_leg.heston = struct( ...
            'x0',     0, ...
            'sigma0', model.heston.sigma0(legIndex), ...
            'k',      model.heston.k(min(legIndex, numel(model.heston.k))), ...
            'eta',    model.heston.eta(legIndex), ...
            'theta',  model.heston.theta(legIndex), ...
            'rho',    model.heston.rho(legIndex), ...
            'ttm',    TTM);

        m_leg.bates = struct( ...
            'jump_model', jm, ...
            'ttm',        TTM, ...
            'lambda',     model.bates.lambda(legIndex));

        if jm == "merton"
            m_leg.bates.merton = struct( ...
                'mu',    model.bates.merton.mu(legIndex), ...
                'delta', model.bates.merton.delta(legIndex));
        else
            m_leg.bates.kou = struct( ...
                'p',         model.bates.kou.p(legIndex), ...
                'eta_plus',  model.bates.kou.eta_plus(legIndex), ...
                'eta_minus', model.bates.kou.eta_minus(legIndex));
        end

        cf_handle = @(u) BatesCF(m_leg, u);

        M       = 14;
        delta_z = 0.0025;
        delta_x = [];

        F_up = F + eps;
        F_dn = F - eps;

        [~, call_undisc_up] = FFTEngine(cf_handle, delta_x, delta_z, M, K, F_up);
        [~, call_undisc_dn] = FFTEngine(cf_handle, delta_x, delta_z, M, K, F_dn);

        if strcmpi(otype, 'Call')
            price_up   = DF * call_undisc_up;
            price_down = DF * call_undisc_dn;
        else
            price_up   = DF * (call_undisc_up - (F_up - K));
            price_down = DF * (call_undisc_dn - (F_dn - K));
        end

        delta_val = (price_up - price_down) / (2 * eps);

    else
        % --- Numerical Central Differences via Single-Fixing Engine (MM / MC) ---
        dataset_eu = dataset;
        dataset_eu.fixingCalendar = table(T_opt, legIndex, 'VariableNames', {'fixingDate', 'legIndex'});

        market_base = market;
        market_base.nRealized = 0;
        if isfield(market_base, 'realizedFixings')
            market_base.realizedFixings = [];
        end
        if isfield(market_base, 'realizedSum')
            market_base.realizedSum = 0;
        end

        market_up = market_base;
        market_dn = market_base;

        if legIndex == 1
            market_up.F1 = F + eps;
            market_dn.F1 = F - eps;
        else
            market_up.F2 = F + eps;
            market_dn.F2 = F - eps;
        end

        price_up   = priceAsianOption(model, market_up, dataset_eu, K, char(otype), method, dynamics, Nsim, seed);
        price_down = priceAsianOption(model, market_dn, dataset_eu, K, char(otype), method, dynamics, Nsim, seed);

        delta_val = (price_up - price_down) / (2 * eps);
    end

    %% 4. Assign Delta to Active Leg
    if legIndex == 1
        Delta1 = delta_val;
        Delta2 = 0;
    else
        Delta1 = 0;
        Delta2 = delta_val;
    end
end