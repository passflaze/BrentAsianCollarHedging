function price = MomentMatching(market, model, dataset, K, type, method)
% MOMENTMATCHING Prices an Asian Call or Put using lognormal moment matching.
%
% Inputs:
%   market  - Market data from getMarketData
%   model   - Calibrated volatilities and correlation
%   dataset - Dataset containing fixing calendar and SOFR
%   K       - Option strike
%   type    - "Call" or "Put"
%
% Output:
%   price   - Discounted option price

    %% 1. Dates, discount factor and fixing information

    t0 = market.ValuationDate;
    T  = dataset.fixingCalendar.fixingDate(end);

    if t0 >= T
        DF = 1;
    else
        DF = getDiscountFactor(dataset.sofr, t0, T);
    end

    N_total   = height(dataset.fixingCalendar);
    nRealized = market.nRealized;

    isCall = strcmpi(type, "Call");

    if ~isCall && ~strcmpi(type, "Put")
        error('MomentMatching:InvalidType', ...
              'Option type must be "Call" or "Put".');
    end

    % Remaining fixings, including today's if not yet observed
    allTheta = days(dataset.fixingCalendar.fixingDate - t0) / 365;
    isFuture = allTheta > 0;

    theta = allTheta(isFuture);
    nFuture = numel(theta);

    % Sum of already realized fixing prices
    realizedSum = nRealized * market.realizedFixings;

    % Check consistency between realized and remaining fixings
    assert(nRealized + nFuture == N_total, ...
        'Inconsistent number of realized and future fixings.');

    % Deterministic payoff if all fixings are realized
    if nFuture == 0
        A = realizedSum / N_total;

    if isCall
        price = DF * max(A - K, 0);
    else
        price = DF * max(K - A, 0);
    end
        return;
    end

    % Identify remaining fixings for each futures contract
    futureCalendar = dataset.fixingCalendar(isFuture, :);

    mask1 = futureCalendar.legIndex == 1;
    mask2 = futureCalendar.legIndex == 2;

    %% 2. Select implied volatilities

    if isCall
        sigma1 = model.sigma_impliedCall(1);
        sigma2 = model.sigma_impliedCall(2);
    else
        sigma1 = model.sigma_impliedPut(1);
        sigma2 = model.sigma_impliedPut(2);
    end

    %% 3. Expected value and variance of the Asian average

    n1 = sum(mask1);
    n2 = sum(mask2);

    theta1 = theta(mask1);
    theta2 = theta(mask2);

    w1 = n1 / N_total;
    w2 = n2 / N_total;

    % Expected Asian average
    meanA = (realizedSum + n1*market.F1 + n2*market.F2) / N_total;

    assert(isfinite(meanA) && meanA > 0, ...
        'Invalid expected Asian average.');

    % Variance of the first futures average
    var1 = 0;

    if n1 > 0
        for i = 1:n1
            var1 = var1 + (market.F1/n1)^2 * ...
                (2*(n1-i)+1) * expm1(sigma1^2*theta1(i));
        end
    end

    % Variance of the second futures average
    var2 = 0;

    if n2 > 0
        for i = 1:n2
            var2 = var2 + (market.F2/n2)^2 * ...
                (2*(n2-i)+1) * expm1(sigma2^2*theta2(i));
        end
    end

    % Covariance between the two futures averages
    cov12 = 0;

    if n1 > 0 && n2 > 0
        for i = 1:n1
            cov12 = cov12 + (market.F1*market.F2/n1) * ...
                expm1(model.rho*sigma1*sigma2*theta1(i));
        end
    end

    % Variance of the complete Asian average
    varianceA = w1^2*var1 + w2^2*var2 + 2*w1*w2*cov12;

    %% 4. Lognormal Moment Matching

    % Check variance consistency
    if varianceA < 0
        warning('MomentMatching:NegativeVariance', ...
            'Computed Asian variance is negative: %.6e', varianceA);
    end
    
    % Matched lognormal variance
    v2 = log1p(varianceA / meanA^2);
    v  = sqrt(v2);

    %% 5. Option pricing

    % Deterministic limit when volatility approaches zero
    if v < 1e-12
        if isCall
            price = DF * max(meanA - K, 0);
        else
            price = DF * max(K - meanA, 0);
        end
        return;
    end

    d1 = (log(meanA/K) + 0.5*v2) / v;
    d2 = d1 - v;

    if isCall
        price = DF * (meanA*normcdf(d1) - K*normcdf(d2));
    else
        price = DF * (K*normcdf(-d2) - meanA*normcdf(-d1));
    end

end
