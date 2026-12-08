function [smile_leg1, smile_leg2] = impliedVolatility(valuation_date, market, doPlot)
% IMPLIEDVOLATILITY Extracts Black-76 (r = 0) implied volatility smiles for
% leg 1 and leg 2 from OTM option quotes on the given date.
%
% Inputs:
%   valuation_date - Reference date for time-to-maturity (datetime)
%   market         - Structure containing:
%                    .DataDate     : Market data reference date
%                    .F1           : Futures settlement price for leg 1
%                    .F2           : Futures settlement price for leg 2
%                    .OptionsLeg1  : Option quotes for leg 1
%                    .OptionsLeg2  : Option quotes for leg 2
%   doPlot         - (optional) Logical flag to plot both smiles
%                    (default: false)
%
% Outputs:
%   smile_leg1     - Struct with strictly increasing .K (strikes) and .IV (implied vols)
%   smile_leg2     - Struct with strictly increasing .K (strikes) and .IV (implied vols)

    if nargin < 3
        doPlot = false;
    end

    F1=market.F1;
    F2 = market.F2;
    OptionsLeg1=market.OptionsLeg1;
    OptionsLeg2=market.OptionsLeg2;

    % 1. Extract OTM implied volatility smiles for each leg
    smile_leg1 = extractLegSmile(valuation_date, F1, OptionsLeg1);
    smile_leg2 = extractLegSmile(valuation_date, F2, OptionsLeg2);

    % 2. Optional diagnostic plot
    if doPlot
        figure;
        hold on; grid on;
        plot(smile_leg1.K, 100 * smile_leg1.IV, 'bo-', 'DisplayName', 'Leg 1');
        plot(smile_leg2.K, 100 * smile_leg2.IV, 'rs-', 'DisplayName', 'Leg 2');
        xlabel('Strike (USD/bbl)');
        ylabel('Implied Volatility (%)');
        title(['Volatility Smiles - ' char(string(valuation_date))]);
        legend('Location', 'best');
        hold off;
    end
end

%% Local Helper Function
function smile = extractLegSmile(valuation_date, F, optionsTable)
% EXTRACTLEGSMILE Filters OTM options and inverts Black-76 (r = 0) via fzero.

    % Filter option quotes by relative bid-ask spread for calibration only
    maxRelativeSpread = 0.60;
    
    relativeSpread = ...
        (optionsTable.option_ask - optionsTable.option_bid) ./ optionsTable.mid;
    
    optionsTable = optionsTable(relativeSpread <= maxRelativeSpread, :);
    
    if isempty(optionsTable)
        smile.K  = [];
        smile.IV = [];
        return;
    end

    
    % Select OTM option when both Call and Put exist for a strike;
    % for exact ATM, pick the most liquid option (lowest bid-ask spread);
    % otherwise keep the single available quote (even if ITM)
    uniqueStrikes = unique(optionsTable.strike, 'sorted');
    keepIdx = false(height(optionsTable), 1);
    optTypes = string(optionsTable.option_type);

    for k = 1:length(uniqueStrikes)
        rows = find(optionsTable.strike == uniqueStrikes(k));
        if isscalar(rows)
            % Only one option quoted at this strike: keep it
            keepIdx(rows) = true;
        else
            % Both Call and Put quoted: prefer OTM, or lowest spread if exact ATM
            if uniqueStrikes(k) < F
                selectedRow = rows(strcmpi(optTypes(rows), 'Put'));
            elseif uniqueStrikes(k) > F
                selectedRow = rows(strcmpi(optTypes(rows), 'Call'));
            else
                [~, bestIdx] = min(optionsTable.spread(rows));
                selectedRow  = rows(bestIdx);
            end
            keepIdx(selectedRow) = true;
        end
    end

    T = sortrows(optionsTable(keepIdx, :), 'strike');
    n = height(T);

    K_vec  = T.strike;
    IV_vec = NaN(n, 1);

    sigmaMin = 1e-6;
    sigmaMax = 5.0;

    for i = 1:n
        K          = K_vec(i);
        mktPrice   = T.mid(i);
        optionType = string(T.option_type(i));
        tau        = days(T.expiration(i) - valuation_date) / 365;

        % Basic input validity checks
        if ~isfinite(K) || ~isfinite(tau) || ~isfinite(mktPrice) ...
                || K <= 0 || tau <= 0
            continue;
        end

        % No-arbitrage bounds (Black-76 with r = 0, futures-style margined)
        if strcmpi(optionType, 'Call')
            lowerBound = max(F - K, 0);
            upperBound = F;
        elseif strcmpi(optionType, 'Put')
            lowerBound = max(K - F, 0);
            upperBound = K;
        else
            continue;
        end

        if mktPrice <= lowerBound || mktPrice >= upperBound
            continue;
        end

        % Numerical inversion via fzero on a strictly positive bracket
        objFun = @(sigma) BlackPrice(F, K, tau, sigma, optionType) - mktPrice;

        if objFun(sigmaMin) * objFun(sigmaMax) < 0
            IV_vec(i) = fzero(objFun, [sigmaMin, sigmaMax]);
        end
    end

    % Remove failed inversions (NaNs)
    valid = isfinite(IV_vec);
    K_valid  = K_vec(valid);
    IV_valid = IV_vec(valid);

    % Ensure strictly unique strikes (averages Call & Put if exact ATM K == F)
    [K_unique, ~, idxGroup] = unique(K_valid, 'sorted');
    IV_unique = accumarray(idxGroup, IV_valid, [], @mean);

    smile.K  = K_unique;
    smile.IV = IV_unique;
end