clc; close all; clear;

% Class parameters: [Mean, StdDev, Prior]
classes = {
    'Pedestrian',   1.0, 0.2;  % Example values
    'Cyclist',      1.8, 0.3;  % Example values
    'Motorcycle',   2.2, 0.5; % Example values
    'Car',          4.8, 0.74; % Example values
    'Truck',        12.0, 2.0; % Example values
};

% Measurement parameters
measured_length = 2.5378; % Measured length
measured_sig = 0.2950;    % Measurement uncertainty

% Initialize variables
num_classes = size(classes, 1);
[probs, likelihoods] = helper_calculate_class_probs(classes, measured_length, measured_sig);

% Range for plotting
X = 0:0.001:20;

% Initialize figure
figure;
hold on;
grid on;
colors = lines(size(classes, 1)); % Generate distinct colors for each class

% Plot likelihoods for each class
for i = 1:size(classes, 1)
    % Extract parameters for the class
    class_name = classes{i, 1};
    class_mu = classes{i, 2};
    class_sig = classes{i, 3};

    % Plot the class PDF
    plot(X, normpdf(X, class_mu, class_sig), ...
         'DisplayName', class_name, ...
         'LineWidth', 1.5, ...
         'Color', colors(i, :));
end

% Display results
confidence = max(likelihoods);
disp('--- Results ---');
fprintf('Confidence: %.2f%%\n', confidence * 100);
disp('---------------');

for i = 1:num_classes
    fprintf('Class: %s\n', classes{i, 1});
    fprintf('Posterior Probability: %.2f%%\n', probs(i)*100);
end

% Plot the measurement distribution
plot(X, normpdf(X, measured_length, measured_sig), ...
     'DisplayName', 'Measurement', ...
     'HandleVisibility','off', ...
     'LineWidth', 2.0, ...
     'Color', 'black');

% Add a vertical dashed line at the measured length
y_limits = ylim; % Get current y-axis limits
line([measured_length measured_length], y_limits, ...
     'Color', 'black', 'LineStyle', '--', ...
     'DisplayName', 'Measured Length');

% Add legend, title, and labels
legend('Location', 'northeast', 'FontSize', 10);
title('Class and Measurement Likelihoods', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('Length (m)', 'FontSize', 12);
ylabel('Probability Density', 'FontSize', 12);

% Adjust axes limits for better visualization
xlim([0 20]);
ylim([0 y_limits(2)+0.5]);
hold off;