function price = BlackPrice(F,K,tau,sigma,optionType)
% BLACKPRICE Computes the Black-76 (Asay) price of a European option on futures.
%
% Inputs:
%   F          - Current futures price
%   K          - Option strike price
%   tau        - Time to expiration (in years)
%   sigma      - Annualized volatility
%   optionType - Option type ('Call' or 'Put')
%
% Output:
%   price      - Theoretical option price (undiscounted)

    if sigma <= 0 || tau <= 0
        error('Sigma e tau devono essere positivi');
    end

    d1 = (log(F/K) + 0.5*sigma^2*tau) / ...
         (sigma*sqrt(tau));

    d2 = d1 - sigma*sqrt(tau);

    if strcmpi(optionType,'Call')
        price = F*normcdf(d1) - K*normcdf(d2);

    elseif strcmpi(optionType,'Put')
        price = K*normcdf(-d2) - F*normcdf(-d1);

    else
        error('Tipo di opzione non valido');
    end

end