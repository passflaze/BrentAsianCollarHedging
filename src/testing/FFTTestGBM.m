function [rmse, errors] = FFTTestGBM(sigma, TTM, strikes, F0)
% FFTTESTGBM Valida FFTEngine confrontando i prezzi Call con Black-76 (r = 0)
% nel caso di Moto Browniano Geometrico e stampa le metriche di errore.

    rn_drift = -0.5 * sigma^2 * TTM;
    variance = sigma^2 * TTM;

    gbm_char_function = @(u) exp(1i * u * rn_drift - 0.5 * variance * (u.^2));

    strikes = strikes(:);
    [~, fft_price] = FFTEngine(gbm_char_function, [], 0.0025, 14, strikes, F0);
    fft_price = fft_price(:);

    black_price = zeros(size(strikes));
    for i = 1:length(strikes)
        black_price(i) = BlackPrice(F0, strikes(i), TTM, sigma, "call");
    end

    % Metriche di errore
    errors     = fft_price - black_price;
    abs_errors = abs(errors);
    rel_errors = abs_errors ./ max(black_price, eps);

    rmse    = sqrt(mean(errors.^2));
    mae     = mean(abs_errors);
    max_err = max(abs_errors);

    % Print formattato in console
    fprintf('\n================================================================================\n');
    fprintf('  FFT ENGINE VALIDATION (GBM | F0 = %.2f, sigma = %.1f%%, TTM = %.2fy)\n', ...
            F0, 100 * sigma, TTM);
    fprintf('================================================================================\n');
    fprintf('  %-8s | %-9s | %-14s | %-14s | %-12s | %-10s\n', ...
            'Strike', 'K / F0', 'Black-76', 'FFT Price', 'Abs Error', 'Rel Err');
    fprintf('--------------------------------------------------------------------------------\n');
    for i = 1:length(strikes)
        fprintf('  %-8.2f | %-9.2f | %-14.8f | %-14.8f | %-12.3e | %-10.3e\n', ...
                strikes(i), strikes(i) / F0, black_price(i), fft_price(i), ...
                abs_errors(i), rel_errors(i));
    end
    fprintf('--------------------------------------------------------------------------------\n');
    fprintf('  RMSE          : %.4e\n', rmse);
    fprintf('  MAE           : %.4e\n', mae);
    fprintf('  Max Abs Error : %.4e\n', max_err);
    fprintf('================================================================================\n\n');

    % Plot diagnostico
    figure;
    subplot(2, 1, 1);
    plot(strikes, black_price, 'ko-', 'LineWidth', 1.2, 'DisplayName', 'Black-76');
    hold on; grid on;
    plot(strikes, fft_price, 'rx--', 'LineWidth', 1.2, 'DisplayName', 'FFT Engine');
    xlabel('Strike K');
    ylabel('Call Price');
    title(sprintf('GBM Validation: FFT vs Black-76 (RMSE = %.2e)', rmse));
    legend('Location', 'best');
    hold off;

    subplot(2, 1, 2);
    plot(strikes, errors, 'b.-', 'LineWidth', 1.2);
    grid on;
    xlabel('Strike K');
    ylabel('Error (FFT - Black)');
    title('Pricing Error across Strikes');
end