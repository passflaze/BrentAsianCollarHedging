function PnL = ComputePnL(active_positions, market, prev_market, ...
    pCollar, prevpCollar, collar_qty, expiryInfo, hedging_params)
% COMPUTEPNL Computes the daily Mark-to-Market (MtM) PnL (in USD) of the hedged
% portfolio (hedging options, hedging futures, and the Asian collar) using
% yesterday's open positions evaluated at today's market prices.
%
% Inputs:
%   active_positions - Struct of contract positions held from yesterday to today:
%                        .options (table: option_ticker, option_type, quantity)
%                        .futures (struct: .F1.quantity, .F2.quantity)
%   market           - Today's market snapshot
%   prev_market      - Yesterday's market snapshot
%   pCollar          - Today's unit model price of the Asian collar (per barrel)
%   prevpCollar      - Yesterday's unit model price of the Asian collar (per barrel)
%   collar_qty       - Signed collar quantity (+1 Long, -1 Short; default: -1)
%   expiryInfo       - (Optional) Table of options expiring today with columns
%                      (option_ticker, option_type, payoff) (default: table())
%   hedging_params   - Struct of notional scaling parameters:
%                        .notional_contract (barrels per option/futures contract)
%                        .notional_collar   (barrels per Asian collar)
%
% Output:
%   PnL              - Total daily Mark-to-Market PnL in USD
%
% Missing option quotes:
%   If an option is unavailable on either valuation date, its daily
%   PnL contribution is skipped. Existing positions remain unchanged.

    if nargin < 6 || isempty(collar_qty)
        collar_qty = -1;
    end

    if nargin < 7 || isempty(expiryInfo)
        expiryInfo = table();
    end

    PnL = 0;

    %% 1. Hedging Options MtM PnL

    opt = active_positions.options;

    if ~isempty(opt)

        options_market_yesterday = ...
            [prev_market.OptionsLeg1; prev_market.OptionsLeg2];

        options_market_today = ...
            [market.OptionsLeg1; market.OptionsLeg2];

        for i = 1:height(opt)

            ticker   = opt.option_ticker(i);
            otype    = opt.option_type(i);
            quantity = opt.quantity(i);

            if quantity == 0
                continue;
            end

            % Find the option in yesterday's market data
            mask_yesterday = ...
                (options_market_yesterday.option_ticker == ticker) & ...
                (options_market_yesterday.option_type == otype);

            if ~any(mask_yesterday)
                continue;
            end

            price_yesterday = options_market_yesterday.mid( ...
                find(mask_yesterday, 1));

            if ~isfinite(price_yesterday)
                continue;
            end

            %% Check Whether the Option Has Expired

            idx_expiry = [];

            if ~isempty(expiryInfo)
                idx_expiry = find( ...
                    string(expiryInfo.option_ticker) == string(ticker) & ...
                    string(expiryInfo.option_type) == string(otype), 1);
            end

            if ~isempty(idx_expiry)

                % Expired option: use terminal payoff
                price_today = expiryInfo.payoff(idx_expiry);

            else

                % Live option: use current market mid price
                mask_today = ...
                    (options_market_today.option_ticker == ticker) & ...
                    (options_market_today.option_type == otype);

                if ~any(mask_today)
                    continue;
                end

                price_today = options_market_today.mid( ...
                    find(mask_today, 1));

                if ~isfinite(price_today)
                    continue;
                end

            end

            % Accumulate option PnL
            PnL = PnL + quantity * (price_today - price_yesterday) * hedging_params.notional_contract;

        end
    end

    %% 2. Hedging Futures MtM PnL

    MtM_F1 = (market.F1 - prev_market.F1) * ...
             active_positions.futures.F1.quantity * hedging_params.notional_contract;

    MtM_F2 = (market.F2 - prev_market.F2) * ...
             active_positions.futures.F2.quantity * hedging_params.notional_contract;

    PnL = PnL + MtM_F1 + MtM_F2;

    %% 3. Asian Collar MtM PnL

    PnL = PnL + collar_qty * (pCollar - prevpCollar) * hedging_params.notional_collar;

end