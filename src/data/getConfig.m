function config = getConfig()

    % GETCONFIG Defines contract specifications and preprocessing settings.
    %
    % Output:
    %   config - Structure containing contract characteristics,
    %            market data paths and filtering parameters

    %% Data source

    config.tag = "train";

    config.inputFile = ...
        "data/raw/unpivoted_bid_offer_train_clean.parquet";

    %% Contract specifications

    config.leg1 = "COJ21";
    config.leg2 = "COK21";

    config.startDate = datetime(2020,1,6);
    config.endDate = datetime(2021,2,28);

    dates = (config.startDate:config.endDate)';

    config.valuationDates = dates(~isweekend(dates));
    %% Liquidity filters

    config.maxRelativeSpread = 0.60;
    config.minOptionMid = 0;

    %% Fixing calendar

    config.fixingStart = datetime(2021,2,1);
    config.fixingEnd = datetime(2021,2,28);

    config.frontExpiryDate = datetime(2021,2,26);

    % Generate fixing dates excluding weekends
    dates = (config.fixingStart:config.fixingEnd)';

    isWeekday = ~ismember(weekday(dates), [1 7]);

    config.fixingDates = dates(isWeekday);


end