function [active_positions, expiryCashFlow, expiryInfo] = ...
    SettleExpiredOptions(active_positions, market, dataset, config, notional_contract)
% SETTLEEXPIREDOPTIONS Handles cash settlement of expired European
% hedging options.
%
% Time convention:
%   The underlying futures price observed on date t is assumed to be
%   known and available for valuation and trading on the same date.
%
% The function:
%   1. Identifies expired options with nonzero contract positions.
%   2. Retrieves their contract specifications.
%   3. Obtains the underlying futures settlement at expiration.
%   4. Computes their unit terminal payoffs and USD cash flows.
%   5. Stores settlement information for PnL accounting.
%   6. Sets expired option quantities to zero.
%
% Assumption:
%   Options are settled in cash at their intrinsic value.
%
% Inputs:
%   active_positions  - Current futures and option contract positions
%   market            - Current market snapshot
%   dataset           - Historical market and contract data
%   config            - Underlying futures contract identifiers
%   notional_contract - Contract multiplier (barrels per option contract)
%
% Outputs:
%   active_positions  - Updated positions after expiration
%   expiryCashFlow    - Total cash settlement amount in USD
%   expiryInfo        - Table with expiration settlement details (unit payoff)

    %% 1. Initialization

    todayDate = market.ValuationDate;

    expiryCashFlow = 0;

    expiryInfo = table( ...
        strings(0,1), strings(0,1), ...
        zeros(0,1), zeros(0,1), NaT(0,1), ...
        'VariableNames', ...
        {'option_ticker', 'option_type', ...
         'quantity', 'payoff', 'expiration'});

    %% 2. Identify Expired Options

    opts = active_positions.options;

    expired = opts.expiration <= todayDate & ...
              opts.quantity ~= 0;

    if ~any(expired)
        return;
    end

    %% 3. Process Each Expired Option

    for j = find(expired)'

        ticker = string(opts.option_ticker(j));
        otype  = string(opts.option_type(j));
        qty    = opts.quantity(j);
        expiry = opts.expiration(j);

        %% 4. Retrieve Contract Specifications

        mask = ...
            string(dataset.options.option_ticker) == ticker & ...
            string(dataset.options.option_type) == otype;

        contract = dataset.options(mask, :);

        if isempty(contract)
            error('SettleExpiredOptions:MissingContract', ...
                'Contract %s not found.', char(ticker));
        end

        Kvalues = unique(contract.strike);
        futureCodes = unique(string(contract.future_contract_code));

        if numel(Kvalues) ~= 1 || numel(futureCodes) ~= 1
            error('SettleExpiredOptions:InvalidContract', ...
                'Inconsistent contract specifications for %s.', ...
                char(ticker));
        end

        K = Kvalues(1);
        futureCode = futureCodes(1);

        %% 5. Identify Underlying Future

        if futureCode == string(config.leg1)

            futureData = market.FuturesHistory.F1;

        elseif futureCode == string(config.leg2)

            futureData = market.FuturesHistory.F2;

        else

            error('SettleExpiredOptions:UnknownFuture', ...
                'Unknown underlying future for %s.', char(ticker));

        end

        %% 6. Retrieve Underlying Settlement at Expiration

        % Use the settlement observed exactly on the expiration date.
        % The market history contains observations available up to today.

        idx = find(futureData.date == expiry);

        if numel(idx) ~= 1
            error('SettleExpiredOptions:MissingSettlement', ...
                'Missing or ambiguous expiration settlement for %s.', ...
                char(ticker));
        end

        Fexpiry = futureData.underlying_settlement(idx);

        if ~isfinite(Fexpiry)
            error('SettleExpiredOptions:InvalidSettlement', ...
                'Invalid futures settlement for %s.', char(ticker));
        end

        %% 7. Compute Terminal Payoff

        if strcmpi(otype, "Call")

            payoff = max(Fexpiry - K, 0);

        elseif strcmpi(otype, "Put")

            payoff = max(K - Fexpiry, 0);

        else

            error('SettleExpiredOptions:InvalidOptionType', ...
                'Unknown option type for %s.', char(ticker));

        end

        %% 8. Compute Cash Settlement

        cashFlow = qty * payoff * notional_contract;

        expiryCashFlow = expiryCashFlow + cashFlow;

        %% 9. Store Expiration Information

        newRow = table( ...
            ticker, otype, qty, payoff, expiry, ...
            'VariableNames', expiryInfo.Properties.VariableNames);

        expiryInfo = [expiryInfo; newRow];

        %% 10. Remove Expired Option Exposure

        % Preserve the four-row option table structure.
        active_positions.options.quantity(j) = 0;

        %% 11. Print Settlement Diagnostics

        fprintf(['[%s] Option settlement: %s | ' ...
                 'Qty: %.4f | Fexpiry: %.4f | ' ...
                 'Payoff: %.4f | Cash flow: %.4f\n'], ...
            datestr(todayDate), char(ticker), ...
            qty, Fexpiry, payoff, cashFlow);

    end

end