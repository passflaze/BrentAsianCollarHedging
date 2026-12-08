function rho = estimateCorrelation(futuresHistory, params_correlation)
% ESTIMATECORRELATION Estimates the historical EWMA correlation between
% the daily log-returns of F1 and F2 from market.FuturesHistory (a struct
% containing pre-sorted, cleaned .F1 and .F2 tables filtered up to t-1).
%
% Inputs:
%   futuresHistory     - Struct with fields .F1 and .F2 (tables with columns:
%                        date, underlying_settlement)
%   params_correlation - Struct with fields: rho0, lambda, minObs, maxObs
%
% Output:
%   rho                - Estimated correlation coefficient in [-1, 1]

    rho0   = params_correlation.rho0;
    lambda = params_correlation.lambda;
    minObs = params_correlation.minObs;
    maxObs = params_correlation.maxObs;

    % 1. Align F1 and F2 on common dates (automatically drops extra initial
    %    observations in F1 while preserving chronological order)
    [~, idx1, idx2] = intersect(futuresHistory.F1.date, futuresHistory.F2.date, 'sorted');

    p1 = futuresHistory.F1.underlying_settlement(idx1);
    p2 = futuresHistory.F2.underlying_settlement(idx2);

    % 2. Fallback to initial assumption if common historical observations are insufficient
    if length(p1) < minObs + 1
        rho = rho0;
        return;
    end

    % 3. Compute daily log-returns
    r1 = diff(log(p1));
    r2 = diff(log(p2));

    % 4. Rolling window (at most the last maxObs returns)
    N = min(length(r1), maxObs);
    x = r1(end-N+1:end);
    y = r2(end-N+1:end);

    % 5. Exponentially decreasing weights (EWMA)
    w = lambda.^(N-1:-1:0)';
    w = w / sum(w);

    % 6. Weighted means, covariance, and variances
    mx = sum(w .* x);
    my = sum(w .* y);

    covXY = sum(w .* (x - mx) .* (y - my));
    varX  = sum(w .* (x - mx).^2);
    varY  = sum(w .* (y - my).^2);

    % 7. Weighted correlation with numerical safety checks
    if varX <= 0 || varY <= 0
        rho = rho0;
    else
        rho = covXY / sqrt(varX * varY);
        rho = min(max(rho, -1.0), 1.0);
    end
end