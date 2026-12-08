function res = BatesCF(model, u)
% BATESCF Evaluates the characteristic function of the log-return X_T = log(F_T / F_0)
% under the Bates stochastic volatility jump-diffusion model at t = 0.
% Supports both Merton (Gaussian) and Kou (double-exponential) jump specifications.
%
% Inputs:
%   model - Struct containing:
%           .heston : Substruct with Heston diffusion parameters (x0, sigma0, k, theta, eta, rho, ttm)
%           .bates  : Substruct with jump parameters:
%                     .ttm    - Time to maturity in years (tau = T - t0)
%                     .lambda - Poisson jump intensity (expected jumps per year)
%                     And ONE of the following jump-size substructs:
%                     .merton : Substruct with .mu (jump mean), .delta (jump std dev)
%                     .kou    : Substruct with .p (up-jump prob), .eta_plus (> 1, up-jump rate),
%                               .eta_minus (> 0, down-jump rate)
%   u     - Scalar or vector of complex/real Fourier frequencies
%
% Output:
%   res   - Characteristic function E[exp(1i * u * X_T) | F_0] evaluated at u

    % 1. Select single-jump characteristic function from model.bates.jump_model
    jump_model = lower(strtrim(string(model.bates.jump_model)));
    switch jump_model
        case "merton"
            mu    = model.bates.merton.mu;
            delta = model.bates.merton.delta;
            phi_Y = @(z) MertonCF(z, mu, delta);

        case "kou"
            p         = model.bates.kou.p;
            eta_plus  = model.bates.kou.eta_plus;
            eta_minus = model.bates.kou.eta_minus;
            phi_Y     = @(z) KouCF(z, p, eta_plus, eta_minus);

        otherwise
            error('BatesCF:InvalidJumpModel', ...
                  'model.bates.jump_model must be "merton" or "kou". Received: "%s".', jump_model);
    end

    % 2. Extract maturity and Poisson jump intensity
    TTM = model.bates.ttm;
    lbd = model.bates.lambda;

    % 3. Compute martingale compensator: beta = lambda * (E[exp(Y)] - 1)
    beta = lbd * (phi_Y(-1i) - 1);

    % 4. Evaluate compound Poisson jump component and deterministic drift compensator
    jump_term = exp((lbd * TTM) * (phi_Y(u) - 1));
    comp_term = exp(-1i * u * beta * TTM);

    % 5. Combine continuous Heston diffusion CF with compensated jump CF
    heston_term = HestonCF(model, u);
    res = heston_term .* jump_term .* comp_term;
end

%% ========================================================================
%  LOCAL HELPER FUNCTIONS: Single-Jump Characteristic Functions
%  ========================================================================

function phi = MertonCF(u, mu, delta)
% MERTONCF Characteristic function of a normal jump Y ~ N(mu, delta^2).
    phi = exp(1i * u * mu - 0.5 * (delta^2) * (u.^2));
end

function phi = KouCF(u, p, eta_plus, eta_minus)
% KOUCF Characteristic function of an asymmetric double-exponential jump Y:
%   f_Y(y) = p * eta_plus * exp(-eta_plus * y) * 1_{y >= 0}
%          + (1 - p) * eta_minus * exp(eta_minus * y) * 1_{y < 0}
% with p in [0, 1], eta_plus > 1 (for finite E[exp(Y)]), and eta_minus > 0.
    phi = (p * eta_plus) ./ (eta_plus - 1i * u) + ...
          ((1 - p) * eta_minus) ./ (eta_minus + 1i * u);
end