function [Vega1, Vega2, Vega_par] = ComputeVega_EU(option, model, model_up, model_dn, market, dataset, method, dynamics, Nsim, seed, d_vol)
% COMPUTEVEGA_EU Computes partial Vegas (Vega1 w.r.t. leg 1 smile, Vega2 w.r.t. leg 2 smile)
% and total directional Vega for a single European option (per barrel), using pre-bumped
% model structures (model_up, model_dn) already calibrated by the caller:
%   - GBM + "analytic" (Black-76 closed-form Vega scaled by directional smile shift)
%   - Heston + "fft" (Lewis FFT via FFTEngine & HestonCF on pre-calibrated bumped Heston models)
%   - Bates ("batesmerton" / "bateskou") + "fft" (Lewis FFT via FFTEngine & BatesCF on
%     pre-calibrated bumped Bates models)
%   - General fallback ("MomentMatching" / "MonteCarlo" across all dynamics) via
%     single-fixing numerical repricing on pre-bumped models
%
% Inputs:
%   option   - Struct or 1-row table with fields .option_ticker and .option_type
%   model    - Base calibrated model struct (used for ATM/K smile level in analytic GBM)
%   model_up - Upward-bumped model struct (perturbed smile and/or Heston/Bates parameters)
%   model_dn - Downward-bumped model struct (perturbed smile and/or Heston/Bates parameters)
%   market   - Struct containing current market data (ValuationDate, F1, F2,
%              OptionsLeg1, OptionsLeg2, SofrRate, ...)
%   dataset  - Struct containing market tables, SOFR curve, and fixing calendar
%   method   - (Optional) Pricing method: "analytic", "fft", "MomentMatching", or
%              "MonteCarlo" (default: "montecarlo")
%   dynamics - (Optional) Futures dynamics: "gbm" (default), "heston",
%              "batesmerton", or "bateskou"
%   Nsim     - (Optional) Number of Monte Carlo simulation paths (default: 1e5)
%   seed     - (Optional) Fixed RNG seed for Common Random Numbers in Monte Carlo (default: 42)
%   d_vol    - (Optional) Implied volatility perturbation amplitude used to build
%              model_up/model_dn (default: 0.01)
%
% Outputs:
%   Vega1    - Partial Vega w.r.t. leg 1 implied volatility smile (0 if written on F2)
%   Vega2    - Partial Vega w.r.t. leg 2 implied volatility smile (0 if written on F1)
%   Vega_par - Total directional Vega across both legs (Vega1 + Vega2)


    if nargin < 7  || isempty(method),   method   = "montecarlo"; end
    if nargin < 8  || isempty(dynamics), dynamics = "gbm";        end
    if nargin < 9  || isempty(Nsim),     Nsim     = 1e5;          end
    if nargin < 10 || isempty(seed),     seed     = 42;           end
    if nargin < 11 || isempty(d_vol),    d_vol    = 0.01;         end

    if isempty(model_up) || ~isstruct(model_up) || isempty(model_dn) || ~isstruct(model_dn)
        error('ComputeVega_EU:MissingBumpedModels', ...
              'Pre-bumped model structures model_up and model_dn must be provided.');
    end

    if ~isfinite(d_vol) || d_vol <= 0
        error('ComputeVega_EU:InvalidBumpSize', 'd_vol must be a positive finite scalar.');
    end

    ticker = string(option.option_ticker);
    otype  = string(option.option_type);

    %% 1. Identify Underlying Leg (F1 vs. F2) and Validate Market Data for Matching Leg
    idx1 = [];
    if isfield(market, 'OptionsLeg1') && ~isempty(market.OptionsLeg1)
        idx1 = find(strcmpi(string(market.OptionsLeg1.option_ticker), ticker) & ...
                    strcmpi(string(market.OptionsLeg1.option_type),   otype), 1);
    end

    if ~isempty(idx1)
        legIndex = 1;
        opt_row  = market.OptionsLeg1(idx1, :);
        if ~isfield(market, 'F1') || isempty(market.F1) || ~isfinite(market.F1) || market.F1 <= 0
            warning('ComputeVega_EU:MissingLegData', ...
                    'Missing or invalid futures price F1 on %s for option "%s". Returning NaN Vega.', ...
                    datestr(market.ValuationDate), ticker);
            Vega1 = NaN; Vega2 = NaN; Vega_par = NaN;
            return;
        end
        F = market.F1;
    else
        idx2 = [];
        if isfield(market, 'OptionsLeg2') && ~isempty(market.OptionsLeg2)
            idx2 = find(strcmpi(string(market.OptionsLeg2.option_ticker), ticker) & ...
                        strcmpi(string(market.OptionsLeg2.option_type),   otype), 1);
        end

        if ~isempty(idx2)
            legIndex = 2;
            opt_row  = market.OptionsLeg2(idx2, :);
            if ~isfield(market, 'F2') || isempty(market.F2) || ~isfinite(market.F2) || market.F2 <= 0
                warning('ComputeVega_EU:MissingLegData', ...
                        'Missing or invalid futures price F2 on %s for option "%s". Returning NaN Vega.', ...
                        datestr(market.ValuationDate), ticker);
                Vega1 = NaN; Vega2 = NaN; Vega_par = NaN;
                return;
            end
            F = market.F2;
        else
            error('ComputeVega_EU:OptionNotFound', ...
                  'Option "%s" (%s) not found in market.OptionsLeg1 or market.OptionsLeg2.', ...
                  ticker, otype);
        end
    end

    K     = opt_row.strike;
    T_opt = opt_row.expiration;

    if ~isfinite(K) || K <= 0 || isnat(T_opt) || ~isfinite(opt_row.time_to_expiry_days)
        warning('ComputeVega_EU:InvalidContractSpecs', ...
                'Invalid strike or expiration on %s for option "%s" (Leg %d). Returning NaN Vega.', ...
                datestr(market.ValuationDate), ticker, legIndex);
        Vega1 = NaN; Vega2 = NaN; Vega_par = NaN;
        return;
    end

    % Edge case: expired option has zero Vega
    if T_opt <= market.ValuationDate
        Vega1    = 0;
        Vega2    = 0;
        Vega_par = 0;
        return;
    end

    %% 2. Validate Perturbed Model Data on the Matching Leg
    [ok_up, msg_up] = validateLegModelData(model_up, legIndex, method, dynamics);
    [ok_dn, msg_dn] = validateLegModelData(model_dn, legIndex, method, dynamics);

    if ~ok_up || ~ok_dn
        warning('ComputeVega_EU:MissingModelLegData', ...
                'Missing or invalid model data for Leg %d on %s (%s): up=[%s], dn=[%s]. Returning NaN Vega.', ...
                legIndex, datestr(market.ValuationDate), ticker, msg_up, msg_dn);
        Vega1 = NaN; Vega2 = NaN; Vega_par = NaN;
        return;
    end

    if strcmpi(method, "analytic") && strcmpi(dynamics, "gbm")
        [ok_base, msg_base] = validateLegModelData(model, legIndex, method, dynamics);
        if ~ok_base
            warning('ComputeVega_EU:MissingModelLegData', ...
                    'Missing or invalid base smile data for Leg %d on %s (%s): [%s]. Returning NaN Vega.', ...
                    legIndex, datestr(market.ValuationDate), ticker, msg_base);
            Vega1 = NaN; Vega2 = NaN; Vega_par = NaN;
            return;
        end
    end

    %% 3. Common Time-to-Maturity, Discount Factor & Single-Fixing Setup
    TTM = double(opt_row.time_to_expiry_days) / 365;
    if isfield(market, 'SofrRate') && ~isempty(market.SofrRate)
        DF = getDiscountFactor(dataset.sofr, market.ValuationDate, T_opt);
    else
        DF = 1.0;
    end

    dataset_eu = dataset;
    dataset_eu.fixingCalendar = table(T_opt, legIndex, 'VariableNames', {'fixingDate', 'legIndex'});

    market_base = market;
    market_base.nRealized = 0;
    if isfield(market_base, 'realizedFixings')
        market_base.realizedFixings = 0;
    end
    if isfield(market_base, 'realizedSum')
        market_base.realizedSum = 0;
    end

    %% 4. Compute Directional Vega by Pricing Method and Dynamics
    if strcmpi(method, "analytic") && strcmpi(dynamics, "gbm")
        % --- Analytical Black-76 Vega scaled by d_sigma(K) / d_vol ---
        [~, sigma,    ~] = fitSmile(model.smile_leg1,    model.smile_leg2,    market_base, dataset_eu, K);
        [~, sigma_up, ~] = fitSmile(model_up.smile_leg1, model_up.smile_leg2, market_base, dataset_eu, K);
        [~, sigma_dn, ~] = fitSmile(model_dn.smile_leg1, model_dn.smile_leg2, market_base, dataset_eu, K);

        sigma    = sigma(legIndex);
        sigma_up = sigma_up(legIndex);
        sigma_dn = sigma_dn(legIndex);

        if ~isfinite(sigma) || sigma <= 0 || ~isfinite(sigma_up) || sigma_up <= 0 || ~isfinite(sigma_dn) || sigma_dn <= 0
            warning('ComputeVega_EU:InvalidInterpolatedVol', ...
                    'Invalid interpolated volatility for Leg %d at K=%.2f on %s. Returning NaN Vega.', ...
                    legIndex, K, datestr(market.ValuationDate));
            Vega1 = NaN; Vega2 = NaN; Vega_par = NaN;
            return;
        end

        d1       = (log(F / K) + 0.5 * sigma^2 * TTM) / (sigma * sqrt(TTM));
        vega_b76 = DF * F * sqrt(TTM) * normpdf(d1);

        dsigma_deps = (sigma_up - sigma_dn) / (2 * d_vol);
        vega_val    = vega_b76 * dsigma_deps;

    elseif strcmpi(method, "fft") && strcmpi(dynamics, "heston")
        % --- Lewis FFT on Pre-Calibrated Bumped Heston Models ---
        m_leg_up = struct();
        m_leg_up.heston = struct( ...
            'x0',     0, ...
            'sigma0', model_up.heston.sigma0(legIndex), ...
            'k',      model_up.heston.k(legIndex), ...
            'eta',    model_up.heston.eta(legIndex), ...
            'theta',  model_up.heston.theta(legIndex), ...
            'rho',    model_up.heston.rho(legIndex), ...
            'ttm',    TTM);

        m_leg_dn = struct();
        m_leg_dn.heston = struct( ...
            'x0',     0, ...
            'sigma0', model_dn.heston.sigma0(legIndex), ...
            'k',      model_dn.heston.k(legIndex), ...
            'eta',    model_dn.heston.eta(legIndex), ...
            'theta',  model_dn.heston.theta(legIndex), ...
            'rho',    model_dn.heston.rho(legIndex), ...
            'ttm',    TTM);

        M       = 14;
        delta_z = 0.025;
        delta_x = [];

        [~, call_undisc_up] = FFTEngine(@(u) HestonCF(m_leg_up, u), delta_x, delta_z, M, K, F);
        [~, call_undisc_dn] = FFTEngine(@(u) HestonCF(m_leg_dn, u), delta_x, delta_z, M, K, F);

        if strcmpi(otype, 'Call')
            price_up = DF * call_undisc_up;
            price_dn = DF * call_undisc_dn;
        else
            price_up = DF * (call_undisc_up - (F - K));
            price_dn = DF * (call_undisc_dn - (F - K));
        end

        vega_val = (price_up - price_dn) / (2 * d_vol);

    elseif strcmpi(method, "fft") && (strcmpi(dynamics, "batesmerton") || strcmpi(dynamics, "bateskou"))
        % --- Lewis FFT on Pre-Calibrated Bumped Bates (SVJ) Models ---
        if isfield(model_up.bates, 'jump_model') && ~isempty(model_up.bates.jump_model)
            jm_up = lower(strtrim(string(model_up.bates.jump_model)));
        else
            jm_up = erase(lower(strtrim(string(dynamics))), "bates");
        end

        if isfield(model_dn.bates, 'jump_model') && ~isempty(model_dn.bates.jump_model)
            jm_dn = lower(strtrim(string(model_dn.bates.jump_model)));
        else
            jm_dn = erase(lower(strtrim(string(dynamics))), "bates");
        end

        m_leg_up = struct();
        m_leg_up.heston = struct( ...
            'x0',     0, ...
            'sigma0', model_up.heston.sigma0(legIndex), ...
            'k',      model_up.heston.k(legIndex), ...
            'eta',    model_up.heston.eta(legIndex), ...
            'theta',  model_up.heston.theta(legIndex), ...
            'rho',    model_up.heston.rho(legIndex), ...
            'ttm',    TTM);
        m_leg_up.bates = struct( ...
            'jump_model', jm_up, ...
            'ttm',        TTM, ...
            'lambda',     model_up.bates.lambda(legIndex));

        m_leg_dn = struct();
        m_leg_dn.heston = struct( ...
            'x0',     0, ...
            'sigma0', model_dn.heston.sigma0(legIndex), ...
            'k',      model_dn.heston.k(legIndex), ...
            'eta',    model_dn.heston.eta(legIndex), ...
            'theta',  model_dn.heston.theta(legIndex), ...
            'rho',    model_dn.heston.rho(legIndex), ...
            'ttm',    TTM);
        m_leg_dn.bates = struct( ...
            'jump_model', jm_dn, ...
            'ttm',        TTM, ...
            'lambda',     model_dn.bates.lambda(legIndex));

        if jm_up == "merton"
            m_leg_up.bates.merton = struct( ...
                'mu',    model_up.bates.merton.mu(legIndex), ...
                'delta', model_up.bates.merton.delta(legIndex));
            m_leg_dn.bates.merton = struct( ...
                'mu',    model_dn.bates.merton.mu(legIndex), ...
                'delta', model_dn.bates.merton.delta(legIndex));
        else
            m_leg_up.bates.kou = struct( ...
                'p',         model_up.bates.kou.p(legIndex), ...
                'eta_plus',  model_up.bates.kou.eta_plus(legIndex), ...
                'eta_minus', model_up.bates.kou.eta_minus(legIndex));
            m_leg_dn.bates.kou = struct( ...
                'p',         model_dn.bates.kou.p(legIndex), ...
                'eta_plus',  model_dn.bates.kou.eta_plus(legIndex), ...
                'eta_minus', model_dn.bates.kou.eta_minus(legIndex));
        end

        M       = 14;
        delta_z = 0.0025;
        delta_x = [];

        [~, call_undisc_up] = FFTEngine(@(u) BatesCF(m_leg_up, u), delta_x, delta_z, M, K, F);
        [~, call_undisc_dn] = FFTEngine(@(u) BatesCF(m_leg_dn, u), delta_x, delta_z, M, K, F);

        if strcmpi(otype, 'Call')
            price_up = DF * call_undisc_up;
            price_dn = DF * call_undisc_dn;
        else
            price_up = DF * (call_undisc_up - (F - K));
            price_dn = DF * (call_undisc_dn - (F - K));
        end

        vega_val = (price_up - price_dn) / (2 * d_vol);

    else
        % --- Numerical Repricing via Single-Fixing Engine (MM / MC) ---
        price_up = priceAsianOption(model_up, market_base, dataset_eu, K, char(otype), method, dynamics, Nsim, seed);
        price_dn = priceAsianOption(model_dn, market_base, dataset_eu, K, char(otype), method, dynamics, Nsim, seed);

        vega_val = (price_up - price_dn) / (2 * d_vol);
    end

    %% 5. Assign Vega to Active Leg
    Vega1    = vega_val * (legIndex == 1);
    Vega2    = vega_val * (legIndex == 2);
    Vega_par = Vega1 + Vega2;
end

%% Local Helper: Validate Smile / Heston / Bates Parameters on the Matching Leg
function [isValid, reason] = validateLegModelData(mdl, legIndex, method, dynamics)
    isValid = true;
    reason  = 'OK';

    if isempty(mdl) || ~isstruct(mdl)
        isValid = false;
        reason  = 'model struct is empty';
        return;
    end

    dyn        = lower(strtrim(string(dynamics)));
    isBates    = any(dyn == ["batesmerton", "bateskou"]);
    needSmile  = ~(strcmpi(method, "fft") && (dyn == "heston" || isBates));
    needHeston = (dyn == "heston") || isBates;
    needBates  = isBates;

    %% 1. Validate Implied Volatility Smile (when required)
    if needSmile
        smileField = sprintf('smile_leg%d', legIndex);
        if ~isfield(mdl, smileField) || isempty(mdl.(smileField)) || ~isstruct(mdl.(smileField))
            isValid = false;
            reason  = sprintf('%s missing or empty', smileField);
            return;
        end
        sm = mdl.(smileField);
        if ~isfield(sm, 'K') || ~isfield(sm, 'IV') || isempty(sm.K) || isempty(sm.IV) || ...
           ~any(isfinite(sm.IV) & sm.IV > 0)
            isValid = false;
            reason  = sprintf('%s has no valid positive IV quotes', smileField);
            return;
        end
    end

    %% 2. Validate Heston Diffusion Parameters (Heston & Bates SVJ)
    if needHeston
        if ~isfield(mdl, 'heston') || isempty(mdl.heston) || ~isstruct(mdl.heston)
            isValid = false;
            reason  = 'heston struct missing or empty';
            return;
        end

        reqFields = {'sigma0', 'k', 'eta', 'theta', 'rho'};
        for f = 1:numel(reqFields)
            fn = reqFields{f};
            if ~isfield(mdl.heston, fn) || isempty(mdl.heston.(fn))
                isValid = false;
                reason  = sprintf('heston.%s missing or empty', fn);
                return;
            end
            if numel(mdl.heston.(fn)) < legIndex || ~isfinite(mdl.heston.(fn)(legIndex))
                isValid = false;
                reason  = sprintf('heston.%s(%d) is missing or non-finite', fn, legIndex);
                return;
            end
        end

        s0 = mdl.heston.sigma0(legIndex);
        kv = mdl.heston.k(legIndex);
        et = mdl.heston.eta(legIndex);
        th = mdl.heston.theta(legIndex);
        rh = mdl.heston.rho(legIndex);

        if s0 <= 0 || kv <= 0 || et <= 0 || th <= 0 || abs(rh) > 1
            isValid = false;
            reason  = sprintf('heston parameters out of domain on Leg %d', legIndex);
            return;
        end
    end

    %% 3. Validate Bates Jump Parameters (Merton / Kou SVJ)
    if needBates
        if ~isfield(mdl, 'bates') || isempty(mdl.bates) || ~isstruct(mdl.bates)
            isValid = false;
            reason  = 'bates struct missing or empty';
            return;
        end

        if ~isfield(mdl.bates, 'lambda') || numel(mdl.bates.lambda) < legIndex || ...
           ~isfinite(mdl.bates.lambda(legIndex)) || mdl.bates.lambda(legIndex) < 0
            isValid = false;
            reason  = sprintf('bates.lambda(%d) is missing, non-finite, or negative', legIndex);
            return;
        end

        if isfield(mdl.bates, 'jump_model') && ~isempty(mdl.bates.jump_model)
            jm = lower(strtrim(string(mdl.bates.jump_model)));
        else
            jm = erase(dyn, "bates");
        end

        if jm == "merton"
            if ~isfield(mdl.bates, 'merton') || ~isstruct(mdl.bates.merton)
                isValid = false;
                reason  = 'bates.merton struct missing or empty';
                return;
            end
            mFields = {'mu', 'delta'};
            for f = 1:numel(mFields)
                fn = mFields{f};
                if ~isfield(mdl.bates.merton, fn) || numel(mdl.bates.merton.(fn)) < legIndex || ...
                   ~isfinite(mdl.bates.merton.(fn)(legIndex))
                    isValid = false;
                    reason  = sprintf('bates.merton.%s(%d) is missing or non-finite', fn, legIndex);
                    return;
                end
            end
            if mdl.bates.merton.delta(legIndex) <= 0
                isValid = false;
                reason  = sprintf('bates.merton.delta(%d) must be positive', legIndex);
                return;
            end

        elseif jm == "kou"
            if ~isfield(mdl.bates, 'kou') || ~isstruct(mdl.bates.kou)
                isValid = false;
                reason  = 'bates.kou struct missing or empty';
                return;
            end
            kFields = {'p', 'eta_plus', 'eta_minus'};
            for f = 1:numel(kFields)
                fn = kFields{f};
                if ~isfield(mdl.bates.kou, fn) || numel(mdl.bates.kou.(fn)) < legIndex || ...
                   ~isfinite(mdl.bates.kou.(fn)(legIndex))
                    isValid = false;
                    reason  = sprintf('bates.kou.%s(%d) is missing or non-finite', fn, legIndex);
                    return;
                end
            end
            p_val  = mdl.bates.kou.p(legIndex);
            ep_val = mdl.bates.kou.eta_plus(legIndex);
            em_val = mdl.bates.kou.eta_minus(legIndex);
            if p_val < 0 || p_val > 1 || ep_val <= 1 || em_val <= 0
                isValid = false;
                reason  = sprintf('bates.kou parameters out of domain on Leg %d', legIndex);
                return;
            end

        else
            isValid = false;
            reason  = sprintf('unsupported Bates jump_model "%s"', jm);
            return;
        end
    end
end