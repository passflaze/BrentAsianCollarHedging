function [net_balance, transactionCosts, interestPnL] = UpdateNetBalance(net_balance, sofr, old_active, new_active, market, prev_market, notional_contract)
% UPDATENETBALANCE Updates the cash account (net_balance) by accruing daily
% SOFR interest, settling futures variation margin, deducting futures
% bid-ask transaction costs, and applying cash flows from option trades.
%
% Note on Futures:
%   Futures require no upfront notional outlay upon entry/rebalancing;
%   their cash impact consists of daily variation margin (MtM) settlement
%   and bid-ask execution costs on position changes.
%
% Inputs:
%   net_balance       - Scalar cash balance (in USD) from the previous step
%   sofr              - Annualized continuously compounded SOFR rate (scalar)
%   old_active        - Struct of previous contract positions (.options table, .futures struct)
%   new_active        - Struct of target contract positions (.options table, .futures struct)
%   market            - Struct of today's market snapshot from getMarketData
%   prev_market       - Previous day's market snapshot (or [] on the first day)
%   notional_contract - Contract multiplier (barrels per futures/option contract)
%
% Outputs:
%   net_balance       - Updated scalar cash balance (in USD) after interest,
%                       variation margin, transaction costs, and option trades
%   transactionCosts  - Struct with .options and .futures bid-ask costs (in USD)
%   interestPnL       - Interest earned or paid on the cash balance (in USD)

    %% 1. Accrue Interest on Existing Cash Balance
    if isempty(prev_market)
    delta_t = 0;
    else
        delta_t = days(market.ValuationDate - prev_market.ValuationDate)/365;
    end
    gain_rate = exp(sofr * delta_t);
    interestPnL = net_balance * (gain_rate - 1);
    net_balance = net_balance + interestPnL;


    transactionCosts.options = 0;
    transactionCosts.futures = 0;

    %% Futures Variation Margin

    if ~isempty(prev_market)
        VM1 = old_active.futures.F1.quantity * ...
              (market.F1 - prev_market.F1) * notional_contract;

        VM2 = old_active.futures.F2.quantity * ...
              (market.F2 - prev_market.F2) * notional_contract;

        net_balance = net_balance + VM1 + VM2;
    end

    %% 2. Future bid-ask spread
    dq1 = new_active.futures.F1.quantity - old_active.futures.F1.quantity;
    dq2 = new_active.futures.F2.quantity - old_active.futures.F2.quantity;

    TC1 = notional_contract* (max(dq1, 0) * (market.F1_ask - market.F1) ...
        + max(-dq1, 0) * (market.F1 - market.F1_bid));
    TC2 = notional_contract * (max(dq2, 0) * (market.F2_ask - market.F2) ...
        + max(-dq2, 0) * (market.F2 - market.F2_bid));

    transactionCosts.futures = TC1 + TC2;

    % Deduct futures execution costs from the cash account
    net_balance = net_balance - transactionCosts.futures;

    %% 3. Compute Option Position Changes (Delta Quantities)
    % Ensure both option tables exist even if empty
    old_opts = old_active.options;
    new_opts = new_active.options;

    if isempty(old_opts) && isempty(new_opts)
        return; % No option trades to settle
    end

    % Match old and new option positions by ticker and type
    if isempty(old_opts)
        delta_opts = new_opts;
        delta_opts.delta_qty = delta_opts.quantity;
    elseif isempty(new_opts)
        delta_opts = old_opts;
        delta_opts.delta_qty = -delta_opts.quantity;
    else
        joined = outerjoin(old_opts, new_opts, ...
            'Keys', {'option_ticker', 'option_type'}, ...
            'MergeKeys', true, ...
            'LeftVariables', {'option_ticker', 'option_type', 'quantity'}, ...
            'RightVariables', {'quantity'});

        % Replace missing quantities (newly opened or fully closed options) with 0
        old_qty = fillmissing(joined.quantity_old_opts, 'constant', 0);
        new_qty = fillmissing(joined.quantity_new_opts, 'constant', 0);

        delta_opts = joined(:, {'option_ticker', 'option_type'});
        delta_opts.delta_qty = new_qty - old_qty;
    end

    % Keep only options where a trade actually occurred
    delta_opts = delta_opts(delta_opts.delta_qty ~= 0, :);
    if isempty(delta_opts)
        return;
    end

    %% 3. Compute Cash Cost of Option Trades
    % Stack both legs vertically into a single market options table
    options_market = [market.OptionsLeg1; market.OptionsLeg2];

    trade_cost = 0;
    for i = 1:height(delta_opts)
        ticker = delta_opts.option_ticker(i);
        otype  = delta_opts.option_type(i);
        d_qty  = delta_opts.delta_qty(i);

        % Find matching option in today's market snapshot
        mask = (options_market.option_ticker == ticker) & ...
               (options_market.option_type   == otype);

        if ~any(mask)
            error('UpdateNetBalance:OptionNotFound', ...
                'Option (%s, %s) not found in market data on %s.', ...
                string(ticker), string(otype), string(market.ValuationDate));
        end

        idx = find(mask, 1);

        if d_qty > 0
            price_market = options_market.option_ask(idx);
        else
            price_market = options_market.option_bid(idx);
        end

        trade_cost = trade_cost + d_qty * price_market * notional_contract;
        mid_price = options_market.mid(idx);

        % Options bid ask spread
        transactionCosts.options = transactionCosts.options + abs(d_qty) * ...
                                   abs(mid_price - price_market) * notional_contract;

    end

    %% 4. Update Net Balance (Subtract Cost)
    net_balance = net_balance - trade_cost;

end