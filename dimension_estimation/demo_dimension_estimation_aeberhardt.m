close all; clear; clc;

%% Function: Probability assumption of dimension based on measurement
function p_d = helper_compute_probability(d_cell, d, sig, P_min, P_ref, P_max)
    if d_cell < d
        p_d = -2 * (P_max - P_ref) / (1 + exp((d - d_cell) / sig)) + P_max;
    elseif d_cell == d
        p_d = P_ref;
    else
        p_d = -2 * (P_ref - P_min) / (1 + exp((d - d_cell) / sig)) + 2 * P_ref - P_min;
    end
end

%% Parameters
P_max = 0.9;   % Maximum probability
P_ref = 0.5;   % Reference probability
P_min = 0.1;   % Minimum probability
alpha = 0.9;   % Forgetting factor

d_l_max = 30;             % Maximum discretized length
delta_d_l = 0.1;          % Cell size
d_i_l = (0.5 * delta_d_l):delta_d_l:d_l_max; % Midpoints of discretized cells
num_cells = length(d_i_l); % Number of cells

% Initialize log-odds ratio for binary Bayes filter
L_d_i_l = log(P_ref / (1 - P_ref)) * ones(size(d_i_l));

%% Create synthetic measurements
d_true = 3.0;                          % True object length
num_datapoints = 50;                   % Number of measurements
d_l = d_true + (rand(1, num_datapoints) - 0.5) .* (5.0 .* rand(1, num_datapoints).^1); % Add noise
sig_l = abs(d_l - d_true);             % Variance as a function of distance to the true length
d_l(1:10) = linspace(0, d_true, 10);   % Simulate ramp-up
d_l(31:35) = 10 * ones(1, 5);          % Simulate abrupt change

%% Initialize outputs
d_est = zeros(size(d_l)); % Estimated lengths
sig_est = zeros(size(sig_l)); % Estimated variances

%% Main Loop: Dynamic Length Estimation
for h = 1:num_datapoints
    d_h = d_l(h);        % Current measurement
    sig_h = sig_l(h);    % Current measurement variance

    % Update log-odds for each cell
    for i = 1:num_cells
        p_d_i_l_d = helper_compute_probability(d_i_l(i), d_h, sig_h, P_min, P_ref, P_max);
        L_d_i_l(i) = log(p_d_i_l_d / (1 - p_d_i_l_d)) + ...
                     alpha * L_d_i_l(i) - log(P_ref / (1 - P_ref));
    end
 
    % Recover cumulative density function from log-odds
    cdf_l = 1 - 1 ./ (1 + exp(L_d_i_l));

    % Approximate probability density function
    p_l = [diff(1 - cdf_l), 0];

    % Estimate object length (mean) and variance
    d_est(h) = sum(p_l .* d_i_l);                        % Weighted mean
    sig_est(h) = sqrt(sum(p_l .* (d_i_l - d_est(h)).^2)); % Weighted variance
end

%% Results and Plotting
disp(['Final Estimated Length: ', num2str(d_est(end))]);
disp(['Final Estimated Variance: ', num2str(sig_est(end))]);

% Calculate upper and lower bounds for the tube
upper_bound = d_est + sig_est * 3.0;
lower_bound = d_est - sig_est * 3.0;
grid_points = linspace(0,5,num_datapoints);

% Plot estimated vs true length
figure;
plot(grid_points, d_true * ones(1, num_datapoints), 'k--', 'LineWidth', 1.5);
hold on;
errorbar(grid_points, d_l, sig_l, 'o', 'LineWidth', 1.5);
fill([grid_points, fliplr(grid_points)], ...
     [upper_bound, fliplr(lower_bound)], ...
     'r', 'FaceColor', '#EDB120', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
plot(grid_points, d_est, 'Color', '#EDB120', 'LineWidth', 2.0);

title('Length Estimation');
xlabel('Time Step');
ylabel('Length');
legend('True Length', 'Measurements', '95% Confidence', 'Estimate');
grid on;