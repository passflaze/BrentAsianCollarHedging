function res = HestonCF(model, u)
% HESTONCF Evaluates the Heston characteristic function phi_2(u, t) using
% the "Little Heston Trap" formulation (Albrecher, Mayer, Schoutens &
% Tistaert, 2007), which avoids branch-cut discontinuities of the classic
% Heston representation across integration contours.
%
% Inputs:
%   model - Structure containing .heston with fields:
%             .x0     : Initial log-return / log-forward drift term (0 for futures)
%             .sigma0 : Initial volatility sqrt(v0) (note: squared internally)
%             .k  : Mean-reversion speed of variance
%             .eta    : Long-run variance level
%             .theta  : Volatility of variance (vol-of-vol, lambda in paper)
%             .rho    : Correlation between forward and variance Brownians
%             .ttm    : Time-to-maturity t in years
%   u     - Scalar or vector of complex Fourier frequencies
%
% Output:
%   res   - Complex values of the characteristic function phi_2(u, t)

    % Estrazione dei parametri dalla struct
    x0     = model.heston.x0;
    eta    = model.heston.eta;
    theta  = model.heston.theta;   % vol-of-vol (lambda nella formula del paper)
    kappa  = model.heston.k;
    rho    = model.heston.rho;
    TTM    = model.heston.ttm;
    sigma0 = model.heston.sigma0;  % volatilità iniziale (sigma0^2 = v0)

    % Parametri ausiliari d e g2 (formulazione Little Heston Trap)
    common_term = kappa - rho * theta * 1i .* u;
    d           = sqrt((rho * theta * 1i .* u - kappa).^2 + (theta^2) * (1i .* u + u.^2));
    g2          = (common_term - d) ./ (common_term + d);

    % Esponenti della funzione caratteristica phi_2(u, t)
    exp_dt = exp(-d * TTM);

    term1 = 1i .* u * x0;
    term2 = (eta * kappa / theta^2) * ((common_term -d) * TTM - 2 * log((1 - g2 .* exp_dt) ./ (1 - g2)));
    term3 = (sigma0 / theta)^2 * (common_term-d) .* ((1 - exp_dt) ./ (1 - g2 .* exp_dt));

    res = exp(term1 + term2 + term3);
end