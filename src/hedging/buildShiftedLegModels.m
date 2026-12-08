function [m_up, m_dn, isValid] = buildShiftedLegModels(model, market, leg, d_vol, shift_logic, dynamics, dataset, Kput, Kcall)
% BUILDSHIFTEDLEGMODELS Perturbs the implied volatility smile of a single underlying
% leg by +/- d_vol and updates or recalibrates the corresponding model parameters
% for finite-difference Vega computation.
%
% Inputs:
%   model       - Base calibrated model struct (.smile_leg1, .smile_leg2, and
%                 model-specific substructs such as .heston / .bates)
%   market      - Current market data struct (.ValuationDate, .F1, .F2, option chains)
%   leg         - Underlying futures leg index to perturb (1 or 2)
%   d_vol       - Implied volatility bump amplitude (e.g., 0.01 for 1 vol point)
%   shift_logic - Perturbation direction: "parallel" or "rotation"
%   dynamics    - Underlying dynamics ("gbm", "heston", "batesmerton", or "bateskou")
%   dataset     - (Optional) Dataset struct required when dynamics == "gbm" to
%                 recompute basket implied volatilities via fitSmile
%   Kput        - (Optional) Asian Collar Put strike (used when dynamics == "gbm")
%   Kcall       - (Optional) Asian Collar Call strike (used when dynamics == "gbm")
%
% Outputs:
%   m_up        - Model struct calibrated/updated on the upward-shifted leg smile
%   m_dn        - Model struct calibrated/updated on the downward-shifted leg smile
%   isValid     - Logical flag; false if market futures or smile inputs are invalid

    if nargin < 7, dataset = []; end
    if nargin < 8, Kput    = []; end
    if nargin < 9, Kcall   = []; end

    m_up    = model;
    m_dn    = model;
    isValid = true;

    smileField = sprintf('smile_leg%d', leg);
    futField   = sprintf('F%d', leg);

    %% 1. Validate Futures Quote and Implied Volatility Smile
    if ~isfield(market, futField) || isempty(market.(futField)) || ...
       ~isfinite(market.(futField)) || market.(futField) <= 0
        isValid = false;
        return;
    end

    if ~isfield(model, smileField) || isempty(model.(smileField)) || ~isstruct(model.(smileField))
        isValid = false;
        return;
    end

    smile_leg = model.(smileField);
    if ~isfield(smile_leg, 'K') || ~isfield(smile_leg, 'IV') || ...
       isempty(smile_leg.K) || isempty(smile_leg.IV) || ...
       ~any(isfinite(smile_leg.IV) & smile_leg.IV > 0)
        isValid = false;
        return;
    end

    %% 2. Apply Upward and Downward Volatility Smile Perturbations
    F     = market.(futField);
    shift = CreateShift(smile_leg, F, shift_logic) * d_vol;

    s_up    = smile_leg;
    s_up.IV = max(s_up.IV + shift, 1e-4);

    s_dn    = smile_leg;
    s_dn.IV = max(s_dn.IV - shift, 1e-4);

    m_up.(smileField) = s_up;
    m_dn.(smileField) = s_dn;

    %% 3. Update or Recalibrate Model Parameters According to Dynamics
    if strcmpi(dynamics, "gbm")
        % Recompute basket-level implied volatilities for Call and Put strikes
        if ~isempty(dataset)
            if ~isempty(Kcall)
                [~, m_up.sigma_impliedCall, ~] = fitSmile(m_up.smile_leg1, m_up.smile_leg2, market, dataset, Kcall);
                [~, m_dn.sigma_impliedCall, ~] = fitSmile(m_dn.smile_leg1, m_dn.smile_leg2, market, dataset, Kcall);
            end
            if ~isempty(Kput)
                [~, m_up.sigma_impliedPut, ~]  = fitSmile(m_up.smile_leg1, m_up.smile_leg2, market, dataset, Kput);
                [~, m_dn.sigma_impliedPut, ~]  = fitSmile(m_dn.smile_leg1, m_dn.smile_leg2, market, dataset, Kput);
            end
        end

    elseif strcmpi(dynamics, "heston")
        % Warm-start single-leg Heston recalibration from base model parameters
        h_up = calibrateHeston(market.ValuationDate, market, m_up, leg, model, false);
        h_dn = calibrateHeston(market.ValuationDate, market, m_dn, leg, model, false);

        fields = {'x0', 'sigma0', 'k', 'theta', 'eta', 'rho', 'ttm', 'calib_rmse', 'exitflag'};
        for f = 1:numel(fields)
            fn = fields{f};
            if isfield(m_up.heston, fn) && numel(m_up.heston.(fn)) >= leg
                m_up.heston.(fn)(1, leg) = h_up.(fn);
                m_dn.heston.(fn)(1, leg) = h_dn.(fn);
            end
        end

    elseif strcmpi(dynamics, "batesmerton") || strcmpi(dynamics, "bateskou")
        % Warm-start single-leg Bates (SVJ) recalibration keeping jump intensity lambda fixed
        jm = model.bates.jump_model;
        [b_up, h_up] = calibrateBates(market.ValuationDate, market, m_up, leg, jm, model, false);
        [b_dn, h_dn] = calibrateBates(market.ValuationDate, market, m_dn, leg, jm, model, false);

        for fn = fieldnames(h_up)'
            m_up.heston.(fn{1})(1, leg) = h_up.(fn{1});
            m_dn.heston.(fn{1})(1, leg) = h_dn.(fn{1});
        end
        for fn = {'ttm', 'lambda', 'beta', 'calib_rmse', 'exitflag'}
            m_up.bates.(fn{1})(1, leg) = b_up.(fn{1});
            m_dn.bates.(fn{1})(1, leg) = b_dn.(fn{1});
        end
        for fn = fieldnames(b_up.(jm))'
            m_up.bates.(jm).(fn{1})(1, leg) = b_up.(jm).(fn{1});
            m_dn.bates.(jm).(fn{1})(1, leg) = b_dn.(jm).(fn{1});
        end
    end
end

%% ========================================================================
%  LOCAL HELPER: Compute Strike-Dependent Volatility Shift Direction
%  ========================================================================
function shift = CreateShift(smile_leg, F, shift_logic)
    shift_logic = lower(string(shift_logic));
    if shift_logic == "parallel"
        shift = ones(size(smile_leg.IV));
    elseif shift_logic == "rotation"
        shift = (smile_leg.K > F) - (smile_leg.K < F);
    else
        error('buildShiftedLegModels:InvalidShift', ...
              'shift_logic must be "parallel" or "rotation".');
    end
end