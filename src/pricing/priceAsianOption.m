function price = priceAsianOption(model, market, dataset, K, type, method, dynamics, Nsim, seed)
% PRICEASIANOPTION Main pricing engine and central dispatcher for arithmetic
% Asian Call and Put options (per barrel).
%
% Designed to keep the codebase modular, this function decouples high-level
% valuation and Greek computation routines from model-specific pricing
% implementations by routing calls to the appropriate specialized sub-engine
% based on the selected underlying dynamics and numerical method:
%   - "gbm" + "MonteCarlo"            -> MonteCarlo
%   - "gbm" + "MomentMatching"        -> MomentMatching
%   - "heston" + "MonteCarlo"         -> HestonMonteCarlo
%   - "batesmerton"/"bateskou" + "MC" -> BatesMonteCarlo
%
% Inputs:
%   model    - Struct of calibrated market and model parameters (smiles, rho,
%              Heston/Bates parameters)
%   market   - Struct containing current market snapshot (ValuationDate, F1, F2,
%              realized fixings, SOFR rate, etc.)
%   dataset  - Struct containing fixing calendar, SOFR curve, and reference data
%   K        - Option strike price (scalar)
%   type     - Option payoff type: "Call" or "Put"
%   method   - Numerical pricing method: "MonteCarlo" or "MomentMatching"
%   dynamics - Underlying futures dynamics: "gbm", "heston", "batesmerton",
%              or "bateskou"
%   Nsim     - (Optional) Number of Monte Carlo simulation paths (required when
%              method is "MonteCarlo"; optional/unused for "MomentMatching")
%   seed     - (Optional) RNG seed set prior to Monte Carlo simulation to ensure
%              reproducibility and Common Random Numbers (default: [])
%
% Output:
%   price    - Discounted unit model price of the Asian option (per barrel)

    if nargin < 8
        Nsim = [];
    end

    if nargin < 9
        seed=[];
    end

    method   = lower(string(method));
    dynamics = lower(string(dynamics));

    %% Dispatch to Model- and Method-Specific Pricing Sub-Engine
    switch dynamics

        case "gbm"
            switch method

                case "montecarlo"
                    if isempty(Nsim)
                        error('priceAsianOption:MissingNsim', ...
                            'Nsim is required for Monte Carlo pricing.');
                    end
                    
                    rng(seed);
                    
                    price = MonteCarlo(market, model, dataset, K, type, Nsim);

                case "momentmatching"
                    price = MomentMatching(market, model, dataset, K, type);

                otherwise
                    error('priceAsianOption:InvalidMethod', ...
                        'Unsupported pricing method for GBM.');
            end

        case "heston"
            switch method

                case "montecarlo"
                    if isempty(Nsim)
                        error('priceAsianOption:MissingNsim', ...
                            'Nsim is required for Monte Carlo pricing.');
                    end
                    
                    rng(seed);
                    
                    price = HestonMonteCarlo(market, model, dataset, K, type, Nsim, false, true, true);

                otherwise
                    error('priceAsianOption:InvalidMethod', ...
                        'Unsupported pricing method for Heston.');
            end

        case {"batesmerton","bateskou"}
            switch method

                case "montecarlo"
                    if isempty(Nsim)
                        error('priceAsianOption:MissingNsim', ...
                            'Nsim is required for Monte Carlo pricing.');
                    end
                    
                    rng(seed);
                    
                    price = BatesMonteCarlo(market, model, dataset, K, type, Nsim, false, true, true);

                otherwise
                    error('priceAsianOption:InvalidMethod', ...
                        'Unsupported pricing method for Bates.');
            end

        otherwise
            error('priceAsianOption:InvalidDynamics', ...
                'Unknown futures dynamics.');
    end

end