function [price, ci, se] = MonteCarlo(market, model, dataset, K, type, Nsim)
% MONTECARLO Prices a (possibly seasoned) Asian Call or Put on a two-leg
% futures basket via vectorized bivariate log-normal Monte Carlo simulation.
%
% Inputs:
%   market  - Struct from getMarketData (ValuationDate, SofrRate, F1, F2, nRealized, realizedFixings)
%   model   - Struct from calibrateMarket (rho, sigma_impliedCall/Put)
%   dataset - Struct containing .fixingCalendar (table with fixingDate, legIndex)
%   K       - Fixed basket option strike (scalar)
%   type    - Option type: "Call" or "Put" (case-insensitive)
%   Nsim    - Number of Monte Carlo paths (scalar integer)
%
% Outputs:
%   price   - Discounted Monte Carlo option price
%   ci      - 1x2 vector [lower, upper] for the 95% confidence interval
%   se      - Monte Carlo standard error

    %% 1. Setup Dates, Discount Factor & Dynamic Future Fixings
    t0      = market.ValuationDate;
    T       = dataset.fixingCalendar.fixingDate(end);
    DF      = getDiscountFactor(dataset.sofr, t0, T); % usa la tabella SOFR di dataset

    N_total   = height(dataset.fixingCalendar);
    nRealized = market.nRealized;

    isCall = strcmpi(type, "Call");
    if ~isCall && ~strcmpi(type, "Put")
        error('MonteCarlo:InvalidType', 'Option type must be "Call" or "Put".');
    end

    % Compute time-to-fixing for all dates and keep only strictly future ones (theta > 0)
    allTheta = days(dataset.fixingCalendar.fixingDate - t0) / 365;
    isFuture = (allTheta > 0);
    theta    = allTheta(isFuture);
    nFuture  = numel(theta);

    % Sum of already realized fixings
    if nRealized > 0
        realizedSum = nRealized * market.realizedFixings;
    else
        realizedSum = 0;
    end
    

    % Edge case: no future fixings left (at or past maturity)
    if nFuture == 0
        A = realizedSum / N_total;
        if isCall
            price = DF * max(A - K, 0);
        else
            price = DF * max(K - A, 0);
        end
        se = 0;
        ci = [price, price];
        return;
    end

    % Logical masks on the dynamic future fixing calendar
    futureCalendar = dataset.fixingCalendar(isFuture, :);
    mask1          = (futureCalendar.legIndex == 1);
    mask2          = (futureCalendar.legIndex == 2);

    %% 2. Select Volatilities Based on Option Type
    if isCall
        sigma1 = model.sigma_impliedCall(1);
        sigma2 = model.sigma_impliedCall(2);
    else
        sigma1 = model.sigma_impliedPut(1);
        sigma2 = model.sigma_impliedPut(2);
    end

    %% 3. Build Drift Vector (mu) and Covariance Matrix (SIGMA) of size nFuture
    sigmaVec        = zeros(nFuture, 1);
    sigmaVec(mask1) = sigma1;
    sigmaVec(mask2) = sigma2;

    F0_vec        = zeros(nFuture, 1);
    F0_vec(mask1) = market.F1;
    F0_vec(mask2) = market.F2;

    mu = -0.5 * (sigmaVec.^2) .* theta;

    corrMat               = ones(nFuture, nFuture);
    corrMat(mask1, mask2) = model.rho;
    corrMat(mask2, mask1) = model.rho;

    thetaMin = min(theta, theta.');
    SIGMA    = (sigmaVec * sigmaVec.') .* corrMat .* thetaMin;

    %% 4. Vectorized Monte Carlo Simulation
    L       = chol(SIGMA, 'lower');
    Z       = randn(nFuture, Nsim);
    eta     = mu + L * Z;
    F_paths = F0_vec .* exp(eta);

    % Full arithmetic average combining realized fixings and simulated future fixings
    A = (realizedSum + sum(F_paths, 1)) / N_total;

    %% 5. Payoff, Price & 95% Confidence Interval
    if isCall
        payoff = max(A - K, 0);
    else
        payoff = max(K - A, 0);
    end

    discountedPayoff = DF * payoff;

    price = mean(discountedPayoff);
    se    = std(discountedPayoff) / sqrt(Nsim);
    ci    = [price - 1.96 * se, price + 1.96 * se];
end