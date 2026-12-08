function [z_star, price_interpolated] = FFTEngine(char_func, delta_x, delta_z, M, K_star, forward_price)
% FFTENGINE Computes European Call option prices (futures-style, r = 0) via
% Fast Fourier Transform (FFT) using Lewis's representation (alpha = -0.5).
%
% Inputs:
%   char_func     - Function handle @(u) for the log-return characteristic
%                   function phi(u) = E[exp(1i * u * log(F_T / F_0))],
%                   supporting vectorized complex inputs u.
%   delta_x       - Frequency grid step size (leave empty [] if delta_z is given)
%   delta_z       - Log-moneyness grid step size (leave empty [] if delta_x is given)
%   M             - Exponent defining the number of grid points N = 2^M
%   K_star        - Target strike(s) at which to interpolate the Call price
%   forward_price - Current forward/futures price F0
%
% Outputs:
%   z_star             - Target log-moneyness log(K_star / forward_price)
%   price_interpolated - Interpolated European Call price(s) at K_star

    N = 2^M;

    %% 1. Gestione dei passi di griglia (relazione di Nyquist: delta_x * delta_z = 2*pi / N)
    if ~isempty(delta_x) && isempty(delta_z)
        delta_z = (2 * pi) / (N * delta_x);
    elseif isempty(delta_x) && ~isempty(delta_z)
        delta_x = (2 * pi) / (N * delta_z);
    elseif ~isempty(delta_x) && ~isempty(delta_z)
        if abs(delta_x * delta_z - (2 * pi) / N) > 1e-12
            error('FFTEngine:InvalidGridSteps', ...
                  'delta_x e delta_z devono soddisfare delta_x * delta_z = 2*pi / N.');
        end
    else
        error('FFTEngine:MissingGridStep', ...
              'Specificare almeno uno tra delta_x e delta_z.');
    end

    %% 2. Costruzione delle griglie simmetriche centrate in zero
    zn = ((N - 1) * delta_z) / 2;
    z1 = -zn;
    xn = ((N - 1) * delta_x) / 2;
    x1 = -xn;

    x_vec = x1 : delta_x : xn;   % Griglia delle frequenze u (1 x N)
    z_vec = z1 : delta_z : zn;   % Griglia del log-moneyness log(K/F0) (1 x N)

    %% 3. Valutazione dell'integrando di Lewis (shift fisso alpha = -0.5)
    % Convenzione standard: phi(u) = E[exp(i * u * X_T)], valutata in u = x - 0.5i
    u_shifted = x_vec - 0.5i;
    integrand = char_func(u_shifted) ./ (x_vec.^2 + 0.25);


    %% 4. Calcolo della FFT su griglia centrata (correzione di fase su entrambi gli estremi)
    j_idx        = 0 : (N - 1);
    fft_input    = integrand .* exp(-1i * j_idx * delta_x * z1);
    pre_factor   = delta_x * exp(-1i * x1 * z_vec);
    integral_val = real(pre_factor .* fft(fft_input));

    %% 5. Ricostruzione dei prezzi Call su z_vec e interpolazione su z_star
    call_grid = forward_price * (1 - (exp(0.5 * z_vec) / (2 * pi)) .* integral_val);

    z_star             = log(K_star / forward_price);
    price_interpolated = spline(z_vec, call_grid, z_star);
end